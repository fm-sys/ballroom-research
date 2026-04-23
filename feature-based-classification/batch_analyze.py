"""
Batch-Analyse-Skript für Audio-Feature-Extraktion.
Wählt zufällig N Dateien pro Genre aus und speichert die Ergebnisse in einer CSV.

Usage:
    python batch_analyze.py --input /path/to/genres --output results.csv --num-files 10
    python batch_analyze.py -i /path/to/genres -o results.csv -n 50
    python batch_analyze.py  # Uses defaults from script
"""

import argparse
import csv
import random
from multiprocessing import Pool, cpu_count
from pathlib import Path
from queue import Queue
from threading import Thread

from tqdm import tqdm

from signature_extractor import AudioFeatureExtractor


def get_random_audio_files(base_path, num_files=None):
    """
    Wählt zufällig num_files Audio-Dateien aus jedem Unterverzeichnis.

    Args:
        base_path: Basisverzeichnis mit Unterordnern
        num_files: Anzahl der zufällig ausgewählten Dateien pro Ordner
                   (None = alle Dateien verwenden)

    Returns:
        dict: {genre: [file_paths]}
    """
    base_path = Path(base_path)
    audio_extensions = {'.mp3'}

    selected_files = {}

    # Durchsuche alle Unterverzeichnisse
    for subdir in base_path.iterdir():
        if not subdir.is_dir():
            continue

        genre = subdir.name

        # Finde alle Audio-Dateien im Unterverzeichnis
        audio_files = [
            f for f in subdir.iterdir()
            if f.is_file() and f.suffix.lower() in audio_extensions
        ]

        if len(audio_files) == 0:
            print(f"Warnung: Keine Audio-Dateien in {genre} gefunden")
            continue

        # Wähle Dateien: alle oder zufällige Auswahl
        if num_files is None:
            # All-Files-Modus: verwende alle Dateien
            selected = audio_files
            print(f"{genre}: Alle {len(audio_files)} Dateien ausgewählt")
        else:
            # Random-Modus: wähle zufällig num_files Dateien
            num_to_select = min(num_files, len(audio_files))
            selected = random.sample(audio_files, num_to_select)
            print(f"{genre}: {num_to_select} von {len(audio_files)} Dateien ausgewählt (zufällig)")

        selected_files[genre] = selected


    return selected_files


def analyze_file_worker(args):
    """
    Worker-Funktion für parallele Audio-Feature-Extraktion.

    Args:
        args: Tuple (audio_file_path, genre)

    Returns:
        dict mit Ergebnissen oder None bei Fehler
    """
    audio_file, genre = args

    try:
        # Jeder Worker braucht seinen eigenen Extractor
        extractor = AudioFeatureExtractor()

        # Extrahiere Features
        features = extractor.extract_features(str(audio_file))

        # Formatiere Ergebnis
        row = {
            'genre': genre,
            'filename': audio_file.name,
            'filepath': str(audio_file),
            'meter': features['meter'],
            'bpm': f"{features['bpm']:.2f}" if features['bpm'] else 'N/A',
            'onset_density': f"{features['onset_density']:.3f}",
            'position_variance': f"{features['position_variance']:.3f}",
            'beat_strength': f"{features['beat_strength']:.3f}",
            'downbeat_strength': f"{features['downbeat_strength']:.3f}",
            'onbeat_ratio': f"{features['onbeat_ratio']:.3f}",
            'beat_pos_1': f"{features['beat_pos_1']:.3f}",
            'beat_pos_1e': f"{features['beat_pos_1e']:.3f}",
            'beat_pos_1+': f"{features['beat_pos_1+']:.3f}",
            'beat_pos_1a': f"{features['beat_pos_1a']:.3f}",
            'beat_pos_2': f"{features['beat_pos_2']:.3f}",
            'beat_pos_2e': f"{features['beat_pos_2e']:.3f}",
            'beat_pos_2+': f"{features['beat_pos_2+']:.3f}",
            'beat_pos_2a': f"{features['beat_pos_2a']:.3f}",
            'beat_pos_3': f"{features['beat_pos_3']:.3f}",
            'beat_pos_3e': f"{features['beat_pos_3e']:.3f}",
            'beat_pos_3+': f"{features['beat_pos_3+']:.3f}",
            'beat_pos_3a': f"{features['beat_pos_3a']:.3f}",
            'beat_pos_4': f"{features['beat_pos_4']:.3f}",
            'beat_pos_4e': f"{features['beat_pos_4e']:.3f}",
            'beat_pos_4+': f"{features['beat_pos_4+']:.3f}",
            'beat_pos_4a': f"{features['beat_pos_4a']:.3f}"
        }
        return row

    except Exception as e:
        # Fehlerfall
        error_row = {
            'genre': genre,
            'filename': audio_file.name,
            'filepath': str(audio_file),
            'meter': 'ERROR',
            'bpm': 'ERROR',
            'onset_density': 'ERROR',
            'position_variance': 'ERROR',
            'beat_strength': 'ERROR',
            'downbeat_strength': 'ERROR',
            'onbeat_ratio': 'ERROR',
            'beat_pos_1': 'ERROR',
            'beat_pos_1e': 'ERROR',
            'beat_pos_1+': 'ERROR',
            'beat_pos_1a': 'ERROR',
            'beat_pos_2': 'ERROR',
            'beat_pos_2e': 'ERROR',
            'beat_pos_2+': 'ERROR',
            'beat_pos_2a': 'ERROR',
            'beat_pos_3': 'ERROR',
            'beat_pos_3e': 'ERROR',
            'beat_pos_3+': 'ERROR',
            'beat_pos_3a': 'ERROR',
            'beat_pos_4': 'ERROR',
            'beat_pos_4e': 'ERROR',
            'beat_pos_4+': 'ERROR',
            'beat_pos_4a': 'ERROR',
            'error': str(e)
        }
        return error_row


def analyze_and_save_to_csv(base_path, output_csv, num_files=None, workers=None):
    """
    Analysiert zufällig ausgewählte Audio-Dateien und speichert die Ergebnisse in CSV.

    Args:
        base_path: Pfad zum Verzeichnis mit Unterordnern (ein Ordner pro Genre/Klasse)
        output_csv: Pfad zur Ausgabe-CSV-Datei
        num_files: Anzahl der zufällig ausgewählten Dateien pro Ordner
                   (None = alle Dateien verwenden)
        workers: Anzahl paralleler Worker (None = cpu_count())
    """
    # Wähle zufällige Dateien aus
    print(f"Suche Audio-Dateien in: {base_path}\n")
    selected_files = get_random_audio_files(base_path, num_files)

    if not selected_files:
        print("Fehler: Keine Audio-Dateien gefunden!")
        return

    # Zähle Gesamtanzahl
    total_files = sum(len(files) for files in selected_files.values())
    print(f"\nInsgesamt {total_files} Dateien zur Analyse ausgewählt")

    # Bestimme Anzahl der Workers
    if workers is None:
        workers = cpu_count()

    print(f"Verwende {workers} parallele Worker\n")

    # CSV-Datei vorbereiten
    fieldnames = [
        'genre',
        'filename',
        'filepath',
        'meter',
        'bpm',
        'onset_density',
        'position_variance',
        'beat_strength',
        'downbeat_strength',
        'onbeat_ratio',
        'beat_pos_1',
        'beat_pos_1e',
        'beat_pos_1+',
        'beat_pos_1a',
        'beat_pos_2',
        'beat_pos_2e',
        'beat_pos_2+',
        'beat_pos_2a',
        'beat_pos_3',
        'beat_pos_3e',
        'beat_pos_3+',
        'beat_pos_3a',
        'beat_pos_4',
        'beat_pos_4e',
        'beat_pos_4+',
        'beat_pos_4a'
    ]

    # Erstelle Liste aller Tasks (file, genre) Paare
    tasks = []
    for genre, files in selected_files.items():
        for audio_file in files:
            tasks.append((audio_file, genre))

    # Setup CSV writer thread für thread-sicheres Schreiben
    csv_file = None
    csv_writer = None
    csv_queue = None
    csv_consumer = None

    try:
        csv_file = open(output_csv, 'w', newline='', encoding='utf-8')
        csv_writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        csv_writer.writeheader()

        # Create queue and consumer thread for thread-safe CSV writing
        csv_queue = Queue()

        def csv_consume():
            """Consumer thread that writes to CSV from queue."""
            while True:
                item = csv_queue.get()
                if item is None:  # Sentinel value to stop
                    break
                csv_writer.writerow(item)
                csv_queue.task_done()

        csv_consumer = Thread(target=csv_consume, daemon=True)
        csv_consumer.start()

        # Verarbeite Tasks parallel mit Progress Bar
        print("Analysiere Dateien parallel...\n")

        with Pool(processes=workers) as pool:
            with tqdm(total=total_files, desc="Feature-Extraktion", unit="files") as pbar:
                for result in pool.imap(analyze_file_worker, tasks, chunksize=1):
                    if result is not None:
                        csv_queue.put(result)

                        # Bei Fehler auf Console ausgeben
                        if result.get('meter') == 'ERROR':
                            tqdm.write(f"  ⚠ Fehler bei {result['filename']}: {result.get('error', 'Unknown')}")

                    pbar.update(1)

    except Exception as e:
        print(f"\n❌ Fehler während der Analyse: {e}")
        import traceback
        traceback.print_exc()

    finally:
        # Wait for CSV queue to finish and close file
        if csv_queue:
            csv_queue.join()  # Wait for all items to be processed
            csv_queue.put(None)  # Send sentinel to stop consumer
            csv_consumer.join()  # Wait for consumer thread to finish

        if csv_file:
            csv_file.close()

    print(f"\n✅ Analyse abgeschlossen! Ergebnisse gespeichert in: {output_csv}")
    print(f"   Insgesamt {total_files} Dateien analysiert")


def parse_arguments():
    """
    Parst Command-Line-Argumente.

    Returns:
        argparse.Namespace: Geparste Argumente
    """
    parser = argparse.ArgumentParser(
        description='Batch-Analyse von Audio-Dateien zur Feature-Extraktion',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Beispiele:
  %(prog)s --input /path/to/genres --output results.csv --num-files 10
  %(prog)s -i /path/to/genres -o results.csv -n 50
  %(prog)s -i /path/to/genres -o all_files.csv  # All-Files-Modus (keine -n Option)
  %(prog)s  # Verwendet Standard-Werte (all-files Modus)
        """
    )

    parser.add_argument(
        '-i', '--input',
        type=str,
        default=r"C:/Dateien/Informatik/_Bachelorarbeit/Datasets/2025_BallroomEvenMoreExtended/downloads",
        help='Pfad zum Basisverzeichnis mit Genre-Unterordnern'
    )

    parser.add_argument(
        '-o', '--output',
        type=str,
        default='audio_features_analysis.csv',
        help='Pfad zur Ausgabe-CSV-Datei (default: audio_features_analysis.csv)'
    )

    parser.add_argument(
        '-n', '--num-files',
        type=int,
        default=None,
        help='Anzahl der zufällig ausgewählten Dateien pro Genre (default: None = alle Dateien)'
    )

    parser.add_argument(
        '--seed',
        type=int,
        default=None,
        help='Random Seed für reproduzierbare Ergebnisse (optional)'
    )

    parser.add_argument(
        '--workers', '-j',
        type=int,
        default=None,
        help='Anzahl paralleler Worker (default: Anzahl der CPU-Kerne)'
    )

    return parser.parse_args()


def main():
    """
    Hauptfunktion für Command-Line-Nutzung.
    """
    args = parse_arguments()

    # Setze Random Seed falls angegeben
    if args.seed is not None:
        random.seed(args.seed)
        print(f"🎲 Random Seed gesetzt auf: {args.seed}")

    # Validiere Input-Pfad
    if not Path(args.input).exists():
        print(f"❌ Fehler: Input-Pfad existiert nicht: {args.input}")
        return 1

    if not Path(args.input).is_dir():
        print(f"❌ Fehler: Input-Pfad ist kein Verzeichnis: {args.input}")
        return 1

    # Zeige Konfiguration
    print("=" * 80)
    print("BATCH AUDIO FEATURE EXTRACTION")
    print("=" * 80)
    print(f"Input:      {args.input}")
    print(f"Output:     {args.output}")
    if args.num_files is None:
        print(f"Modus:      ALL FILES (alle Dateien pro Genre)")
    else:
        print(f"Num Files:  {args.num_files} pro Genre (zufällige Auswahl)")
    if args.seed is not None:
        print(f"Seed:       {args.seed}")
    if args.workers is not None:
        print(f"Workers:    {args.workers}")
    print("=" * 80)
    print()

    # Führe Analyse durch
    try:
        analyze_and_save_to_csv(
            base_path=args.input,
            output_csv=args.output,
            num_files=args.num_files,
            workers=args.workers
        )
        return 0
    except Exception as e:
        print(f"\n❌ Fehler während der Analyse: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())

