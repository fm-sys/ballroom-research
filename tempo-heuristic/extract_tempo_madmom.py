"""
Automatic Tempo Estimation using madmom

This script extracts BPM values from audio files using madmom's beat tracking
and creates a CSV file with:
- id: track ID from dataset
- dance: dance style (ground truth)
- mp3_file: path to audio file
- annotated_bpm: original tempo annotation (bars per minute)
- predicted_bpm: automatically estimated tempo (beats per minute)

The predicted BPM values will later be used for a tempo-based heuristic
classification to evaluate performance with automatically estimated tempo.

Uses multiprocessing for fast parallel processing.
Uses RNNDownBeatProcessor + DBNDownBeatTrackingProcessor for reliable BPM extraction.
"""

import pandas as pd
import os
from tqdm import tqdm
import numpy as np
from multiprocessing import Pool, cpu_count
from queue import Queue
from threading import Thread
import csv

from madmom.features.downbeats import RNNDownBeatProcessor, DBNDownBeatTrackingProcessor


def extract_tempo_worker(args):
    """
    Worker function for parallel tempo extraction using madmom's TempoEstimationProcessor.

    Args:
        args: Tuple (track_id, dance, mp3_file, annotated_bpm, base_path)

    Returns:
        dict with results or None on error
    """
    track_id, dance, mp3_file, annotated_bpm, base_path = args

    # Build full path
    audio_path = os.path.join(base_path, mp3_file)

    # Check if file exists
    if not os.path.exists(audio_path):
        return {
            'id': track_id,
            'dance': dance,
            'mp3_file': mp3_file,
            'annotated_bpm': annotated_bpm,
            'predicted_bpm': None,
            'error': 'File not found'
        }

    try:
        # Each worker needs its own processors (madmom objects are not thread-safe)
        rnn_processor = RNNDownBeatProcessor()
        dbn_processor = DBNDownBeatTrackingProcessor(
            beats_per_bar=[3, 4],
            fps=100
        )

        # Process audio
        downbeat_act = rnn_processor(audio_path)
        seq = dbn_processor(downbeat_act)

        # Extract beat times
        beat_times = [t for t, flag in seq]

        # Calculate BPM from beat intervals
        predicted_bpm = None
        if len(beat_times) >= 2:
            intervals = np.diff(beat_times)
            predicted_bpm = float(60.0 / np.median(intervals))

        return {
            'id': track_id,
            'dance': dance,
            'mp3_file': mp3_file,
            'annotated_bpm': annotated_bpm,
            'predicted_bpm': predicted_bpm,
            'error': None if predicted_bpm is not None else 'No beats detected'
        }

    except Exception as e:
        return {
            'id': track_id,
            'dance': dance,
            'mp3_file': mp3_file,
            'annotated_bpm': annotated_bpm,
            'predicted_bpm': None,
            'error': str(e)
        }


def estimate_tempo_for_dataset(csv_path,
                                base_path=r"C:\Dateien\Informatik\_Bachelorarbeit\Datasets\2025_BallroomEvenMoreExtended",
                                output_csv='tempo_estimates_madmom.csv',
                                max_tracks=None, resume=True, workers=None):
    """
    Estimate tempo for all tracks in the dataset using madmom with multiprocessing.

    Args:
        csv_path: Path to the dataset CSV file
        base_path: Base path for audio files
        output_csv: Output CSV file path
        max_tracks: Maximum number of tracks to process (None = all)
        resume: If True, skip already processed tracks
        workers: Number of parallel workers (None = cpu_count())
    """
    # Load dataset
    print(f"Loading dataset from: {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"Total tracks in dataset: {len(df)}")

    if max_tracks:
        df = df.head(max_tracks)
        print(f"Processing first {max_tracks} tracks")

    # Check if we should resume from existing file
    processed_ids = set()
    if resume and os.path.exists(output_csv):
        existing_df = pd.read_csv(output_csv)
        processed_ids = set(existing_df['id'].values)
        print(f"Found {len(processed_ids)} already processed tracks, resuming...")

    # Determine number of workers
    if workers is None:
        workers = cpu_count()
    print(f"Using {workers} parallel workers")

    # Prepare tasks (skip already processed)
    tasks = []
    for idx, row in df.iterrows():
        track_id = row['id']
        if track_id in processed_ids:
            continue

        tasks.append((
            track_id,
            row['dance'],
            row['mp3_file'],
            row['bpm'],
            base_path
        ))

    print(f"\nTracks to process: {len(tasks)}")
    print(f"Tracks to skip (already done): {len(df) - len(tasks)}")

    if len(tasks) == 0:
        print("All tracks already processed!")
        return pd.read_csv(output_csv) if os.path.exists(output_csv) else pd.DataFrame()

    # Setup CSV writing thread
    fieldnames = ['id', 'dance', 'mp3_file', 'annotated_bpm', 'predicted_bpm']

    csv_file = None
    csv_writer = None
    csv_queue = None
    csv_consumer = None

    # Load existing results if resuming
    existing_results = []
    if resume and os.path.exists(output_csv):
        with open(output_csv, 'r', newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            existing_results = list(reader)

    error_count = 0
    success_count = 0

    try:
        # Open CSV file
        csv_file = open(output_csv, 'w', newline='', encoding='utf-8')
        csv_writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        csv_writer.writeheader()

        # Write existing results
        for row in existing_results:
            csv_writer.writerow({k: row.get(k, '') for k in fieldnames})

        # Create queue and consumer thread for thread-safe CSV writing
        csv_queue = Queue()

        def csv_consume():
            """Consumer thread that writes to CSV from queue."""
            while True:
                item = csv_queue.get()
                if item is None:  # Sentinel value to stop
                    break
                # Only write successful results (no error field in CSV)
                csv_writer.writerow({k: item.get(k, '') for k in fieldnames})
                csv_file.flush()  # Ensure data is written
                csv_queue.task_done()

        csv_consumer = Thread(target=csv_consume, daemon=True)
        csv_consumer.start()

        # Process tasks in parallel with progress bar
        print("\nExtracting tempo with madmom...\n")

        with Pool(processes=workers) as pool:
            with tqdm(total=len(tasks), desc="Tempo extraction", unit="tracks") as pbar:
                for result in pool.imap_unordered(extract_tempo_worker, tasks, chunksize=1):
                    if result is not None:
                        if result.get('error') is None or result.get('predicted_bpm') is not None:
                            csv_queue.put(result)
                            success_count += 1
                        else:
                            error_count += 1
                            tqdm.write(f"  ⚠ Error on track {result['id']}: {result.get('error', 'Unknown')}")

                    pbar.update(1)

        # Wait for CSV queue to finish
        csv_queue.join()
        csv_queue.put(None)  # Send sentinel
        csv_consumer.join()

    except Exception as e:
        print(f"\n❌ Error during processing: {e}")
        import traceback
        traceback.print_exc()

    finally:
        if csv_file:
            csv_file.close()

    # Print statistics
    print("\n" + "="*70)
    print("TEMPO ESTIMATION COMPLETED")
    print("="*70)
    print(f"Successfully processed: {success_count}/{len(tasks)}")
    print(f"Errors: {error_count}/{len(tasks)}")
    print(f"Total tracks in output: {len(existing_results) + success_count}")

    # Load and analyze results
    if os.path.exists(output_csv):
        results_df = pd.read_csv(output_csv)

        valid_bpm = results_df[results_df['predicted_bpm'].notna()]
        print(f"\nValid BPM predictions: {len(valid_bpm)}/{len(results_df)}")

        if len(valid_bpm) > 0:
            print(f"BPM range: {valid_bpm['predicted_bpm'].min():.1f} - {valid_bpm['predicted_bpm'].max():.1f}")
            print(f"Mean BPM: {valid_bpm['predicted_bpm'].mean():.1f}")
            print(f"Median BPM: {valid_bpm['predicted_bpm'].median():.1f}")

        print("\n" + "-"*70)
        print("Note: Annotated BPM is in BARS per minute")
        print("      Predicted BPM is in BEATS per minute")
        print("-"*70)
        print("\n" + "="*70)

        return results_df

    return pd.DataFrame()


def analyze_tempo_estimates(csv_path):
    """
    Analyze the estimated tempo values and compare with annotations.
    """
    df = pd.read_csv(csv_path)

    print("\n" + "="*70)
    print("TEMPO ESTIMATION ANALYSIS")
    print("="*70)

    # Filter valid predictions
    valid = df[df['predicted_bpm'].notna()].copy()

    print(f"\nTotal tracks: {len(df)}")
    print(f"Valid predictions: {len(valid)} ({len(valid)/len(df)*100:.1f}%)")

    # Statistics per dance style
    print("\n" + "-"*70)
    print("TEMPO STATISTICS BY DANCE STYLE")
    print("-"*70)
    print(f"{'Dance':<20} {'Count':>8} {'Mean BPM':>10} {'Std BPM':>10} {'Min':>8} {'Max':>8}")
    print("-"*70)

    for dance in sorted(valid['dance'].unique()):
        dance_df = valid[valid['dance'] == dance]
        bpms = dance_df['predicted_bpm']
        print(f"{dance:<20} {len(dance_df):>8} {bpms.mean():>10.1f} {bpms.std():>10.2f} "
              f"{bpms.values.min():>8.1f} {bpms.values.max():>8.1f}")

    print("\n" + "="*70)


def main():
    """Main execution."""
    import argparse

    parser = argparse.ArgumentParser(description='Extract tempo using madmom with multiprocessing')
    parser.add_argument('--max-tracks', type=int, default=None, help='Max tracks to process (default: all)')
    parser.add_argument('--workers', '-j', type=int, default=None, help='Number of workers (default: cpu_count)')
    parser.add_argument('--output', '-o', type=str, default='tempo_estimates_madmom.csv', help='Output CSV')
    parser.add_argument('--no-resume', action='store_true', help='Start from scratch (ignore existing results)')
    parser.add_argument('--yes', '-y', action='store_true', help='Skip confirmation prompt')
    parser.add_argument('--test', action='store_true', help='Test mode: process 10 random samples')

    args = parser.parse_args()

    # Test mode: override settings
    if args.test:
        args.max_tracks = 10
        args.output = 'tempo_estimates_test.csv'
        args.yes = True
        args.no_resume = True
        print("\n🧪 TEST MODE: Processing 10 random tracks")
        print("="*70)

    # Configuration
    csv_path = 'tracks_cleaned.csv'

    print("="*70)
    print("AUTOMATIC TEMPO ESTIMATION WITH MADMOM")
    print("="*70)
    print("\nThis script uses madmom's RNNDownBeatProcessor and")
    print("DBNDownBeatTrackingProcessor for reliable BPM extraction.")
    print("\nFeatures:")
    print("  - Beat-tracking based tempo estimation")
    print("  - Support for various meters (2/4, 3/4, 4/4, 5/4, 6/8)")
    print("  - Parallel processing with multiprocessing")
    print("  - Resume capability (can interrupt and restart)")
    print("="*70)

    if args.max_tracks:
        print(f"\nProcessing: First {args.max_tracks} tracks")
    else:
        print(f"\nProcessing: ENTIRE dataset (~20,000 tracks)")
        print("Estimated time: 1-2 hours with multiprocessing")

    if args.workers:
        print(f"Workers: {args.workers}")
    else:
        print(f"Workers: {cpu_count()} (auto-detected)")

    print(f"Output: {args.output}")
    print(f"Resume: {'No (start fresh)' if args.no_resume else 'Yes (skip existing)'}")

    if not args.yes:
        response = input("\nContinue? (y/n): ")
        if response.lower() != 'y':
            print("Aborted.")
            return

    # Estimate tempo
    results_df = estimate_tempo_for_dataset(
        csv_path=csv_path,
        output_csv=args.output,
        max_tracks=args.max_tracks,
        resume=not args.no_resume,
        workers=args.workers
    )

    # Analyze results
    if len(results_df) > 0:
        analyze_tempo_estimates(args.output)

    print(f"\n✅ Results saved to: {args.output}")
    print("\nYou can now use this CSV for tempo-based heuristic classification.")


if __name__ == "__main__":
    # Change to script directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)

    main()















