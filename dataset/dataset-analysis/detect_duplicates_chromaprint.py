import argparse
import csv
import subprocess
import json
import sys
import os
from shutil import which
from tqdm import tqdm
from readchar import readkey, key
from multiprocessing import Pool, cpu_count
from numba import njit
import numpy as np
from threading import Thread
from queue import Queue

# Suppress pygame welcome message
os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = '1'

import pygame.mixer

def get_single_key():
    """Get a single keypress without requiring Enter."""
    k = readkey()
    # Handle special keys
    if k == key.ENTER:
        return '\n'
    elif k == key.SPACE:
        return ' '
    return k.lower()


def get_short_path(filepath):
    """Get parent folder name + filename for compact display."""
    parent = os.path.basename(os.path.dirname(filepath))
    filename = os.path.basename(filepath)
    if parent:
        return f"{parent}/{filename}"
    return filename


def find_fpcalc(fpcalc_path=None):
    if fpcalc_path:
        return fpcalc_path
    # Common fallback: current directory or PATH
    here = os.path.join(os.getcwd(), "fpcalc.exe")
    if os.path.exists(here):
        return here
    p = which("fpcalc.exe") or which("fpcalc")
    if p:
        return p
    raise FileNotFoundError("fpcalc.exe not found. Pass --fpcalc PATH or put fpcalc.exe next to the script or on PATH.")


def run_fpcalc(fpcalc, filepath, debug=False):
    """Run fpcalc on a single file and return the fingerprint array."""
    cmd = [fpcalc, "-json", "-raw", filepath]
    if debug:
        print(f"Running: {' '.join(cmd)}")

    proc = subprocess.run(cmd, capture_output=True, check=False, text=True)
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    out = out.strip()

    if proc.returncode != 0 and not out:
        raise RuntimeError(f"fpcalc failed for {filepath}: {proc.stderr.strip()}")

    if debug:
        print(f"fpcalc raw output for {filepath}:\n{out[:500]}")

    # Parse JSON output
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if "fingerprint" in obj and isinstance(obj["fingerprint"], list):
                return obj["fingerprint"]
        except Exception:
            try:
                idx = line.index('{')
                obj = json.loads(line[idx:])
                if "fingerprint" in obj and isinstance(obj["fingerprint"], list):
                    return obj["fingerprint"]
            except Exception:
                pass

    raise RuntimeError(f"Could not extract fingerprint from fpcalc output for {filepath}")


def load_all_fingerprints(files, fpcalc_path=None, debug=False):
    """Load fingerprints for all files (O(n) operation)."""
    fpcalc = find_fpcalc(fpcalc_path)
    if debug:
        print(f"Using fpcalc: {fpcalc}")

    fingerprints = {}
    print(f"Loading fingerprints for {len(files)} files...")

    for filepath in tqdm(files, desc="Generating fingerprints", unit="files"):
        try:
            fp = run_fpcalc(fpcalc, filepath, debug=debug)
            fingerprints[filepath] = fp
            if debug:
                print(f"{filepath}: {len(fp)} values")
        except Exception as e:
            print(f"Warning: Failed to process {filepath}: {e}")
            fingerprints[filepath] = None

    return fingerprints


@njit
def popcount32_jit(x):
    """Count set bits in a 32-bit integer (JIT-compiled)."""
    count = 0
    while x:
        count += x & 1
        x >>= 1
    return count


@njit
def compare_fingerprints_no_offset_jit(fp1, fp2):
    """Compare two fingerprints without offset (JIT-compiled).

    Args:
        fp1: First fingerprint as numpy array
        fp2: Second fingerprint as numpy array

    Returns:
        Similarity score (0.0 to 1.0)
    """
    n = min(len(fp1), len(fp2))
    if n == 0:
        return 0.0

    total_bits = 32 * n
    hamming = 0

    for i in range(n):
        hamming += popcount32_jit(fp1[i] ^ fp2[i])

    similarity = 1.0 - (hamming / total_bits)
    return similarity


@njit
def compare_fingerprints_with_offset_jit(fp1, fp2, max_offset):
    """Compare two fingerprints with offset sliding (JIT-compiled).

    Args:
        fp1: First fingerprint as numpy array
        fp2: Second fingerprint as numpy array
        max_offset: Maximum offset to try

    Returns:
        Best similarity score found
    """
    len1 = len(fp1)
    len2 = len(fp2)

    if len1 == 0 or len2 == 0:
        return 0.0

    best_similarity = 0.0
    longer_len = max(len1, len2)
    total_bits = 32 * longer_len

    # Try offsets from -max_offset to +max_offset
    for offset in range(-max_offset, max_offset + 1):
        if offset < 0:
            # fp2 starts before fp1
            start1 = -offset
            start2 = 0
        else:
            # fp2 starts after fp1
            start1 = 0
            start2 = offset

        # Calculate overlap length
        overlap = min(len1 - start1, len2 - start2)
        if overlap <= 0:
            continue

        # Compare the overlapping region
        hamming = 0
        for i in range(overlap):
            a = fp1[start1 + i]
            b = fp2[start2 + i]
            hamming += popcount32_jit(a ^ b)

        # Add non-overlapping regions as full mismatches
        non_overlap = longer_len - overlap
        hamming_total = hamming + (non_overlap * 32)

        similarity = 1.0 - (hamming_total / total_bits)

        if similarity > best_similarity:
            best_similarity = similarity

    return best_similarity


def popcount32(x):
    """Count set bits in a 32-bit integer."""
    return x.bit_count()


def compare_fingerprints(fp1, fp2, use_offset=False):
    """Compare two fingerprints and return similarity score (0.0 to 1.0).

    Args:
        fp1: First fingerprint array
        fp2: Second fingerprint array
        use_offset: If True, slides fp2 over fp1 within ±min(len1, len2) range.

    Returns:
        Best similarity score found.
    """
    if fp1 is None or fp2 is None:
        return 0.0

    len1, len2 = len(fp1), len(fp2)
    if len1 == 0 or len2 == 0:
        return 0.0

    # Convert to numpy arrays for JIT functions
    fp1_arr = np.array(fp1, dtype=np.uint32)
    fp2_arr = np.array(fp2, dtype=np.uint32)

    # If no offset search requested, use simple comparison
    if not use_offset:
        return compare_fingerprints_no_offset_jit(fp1_arr, fp2_arr)

    # Sliding window approach with offset
    max_offset = min(len1, len2) // 4
    return compare_fingerprints_with_offset_jit(fp1_arr, fp2_arr, max_offset)


def compare_pair_worker(args):
    """Worker-Funktion für parallele Fingerprint-Vergleiche.

    Args:
        args: Tuple (fileA, fileB, fp1, fp2, use_offset, threshold, same_folder)
              Hinweis: threshold wird hier nicht mehr ausgewertet, nur im Hauptprozess.

    Returns:
        (fileA, fileB, score) oder None wenn Vergleich übersprungen (same_folder Filter)
    """
    fileA, fileB, fp1, fp2, use_offset, threshold, same_folder = args

    if same_folder:
        dirA = os.path.dirname(os.path.abspath(fileA))
        dirB = os.path.dirname(os.path.abspath(fileB))
        if dirA != dirB:
            return None  # Vergleich komplett überspringen

    score = compare_fingerprints(fp1, fp2, use_offset)
    return (fileA, fileB, score)


def find_duplicates(files, fpcalc_path=None, threshold=0.65, debug=False, csv_output=None, same_folder=False, use_offset=False, workers=None):
    """Find duplicate audio files by comparing fingerprints.

    Args:
        workers: Number of parallel workers (default: cpu_count())
    """

    # Phase 1: Load all fingerprints (O(n))
    fingerprints = load_all_fingerprints(files, fpcalc_path, debug)

    # Filter out files that failed to process
    valid_files = [f for f in files if fingerprints.get(f) is not None]
    failed_count = len(files) - len(valid_files)

    if failed_count > 0:
        print(f"Warning: {failed_count} file(s) failed to process and will be skipped.")

    if len(valid_files) < 2:
        print("Need at least two valid audio files to compare.")
        return []

    # Phase 2: Compare all pairs (O(n²) comparisons, parallelized)
    n = len(valid_files)
    total_comparisons = (n * (n - 1)) // 2
    results = []

    # Determine number of workers
    if workers is None:
        workers = cpu_count()

    print(f"Comparing {total_comparisons} pairs using {workers} worker(s)...")

    # Build list of all comparison tasks
    tasks = []
    for i in range(n):
        for j in range(i + 1, n):
            fileA = valid_files[i]
            fileB = valid_files[j]
            fp1 = fingerprints[fileA]
            fp2 = fingerprints[fileB]
            tasks.append((fileA, fileB, fp1, fp2, use_offset, threshold, same_folder))

    # Setup CSV writer thread if requested
    # Source - https://stackoverflow.com/a/51132210
    # Posted by kungphu, modified by community. See post 'Timeline' for change history
    # Retrieved 2025-11-13, License - CC BY-SA 4.0
    csv_file = None
    csv_writer = None
    csv_queue = None
    csv_consumer = None

    if csv_output:
        try:
            csv_file = open(csv_output, 'w', newline='', encoding='utf-8')
            fieldnames = ['fileA', 'fileB', 'similarity']
            csv_writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            csv_writer.writeheader()

            # Create queue and consumer thread for thread-safe CSV writing
            csv_queue = Queue()
            completed_tasks = [0]  # Mutable counter for closure

            def csv_consume():
                """Consumer thread that writes to CSV from queue."""
                while True:
                    item = csv_queue.get()
                    if item is None:  # Sentinel value to stop
                        break

                    fileA, fileB, score = item
                    row = {
                        "fileA": get_short_path(fileA),
                        "fileB": get_short_path(fileB),
                        "similarity": round(score, 4),
                    }
                    csv_writer.writerow(row)
                    csv_queue.task_done()

            csv_consumer = Thread(target=csv_consume, daemon=True)
            csv_consumer.start()

        except Exception as e:
            print(f"\n✗ Error opening CSV file: {e}")
            csv_file = None
            csv_writer = None
            csv_queue = None

    try:
        # Process tasks in parallel mit Fortschrittsbalken
        with Pool(processes=workers) as pool:
            with tqdm(total=total_comparisons, desc="Comparing fingerprints", unit="pairs") as pbar:
                for result in pool.imap_unordered(compare_pair_worker, tasks, chunksize=1000):
                    if result is not None:
                        fileA, fileB, score = result

                        # CSV immer schreiben (alle Vergleiche)
                        if csv_queue:
                            csv_queue.put((fileA, fileB, score))

                        # Nur über Threshold als Duplicate merken & ausgeben
                        if score >= threshold:
                            results.append({
                                "fileA": fileA,
                                "fileB": fileB,
                                "score": score,
                            })
                            tqdm.write(f"DUPLICATE: {get_short_path(fileA)} <> {get_short_path(fileB)} -> {score*100:.2f}%")

                    pbar.update(1)

    finally:
        # Wait for CSV queue to finish and close file
        if csv_queue:
            csv_queue.join()  # Wait for all items to be processed
            csv_queue.put(None)  # Send sentinel to stop consumer
            csv_consumer.join()  # Wait for consumer thread to finish

        if csv_file:
            csv_file.close()
            print(f"\n✓ Wrote comparisons to: {csv_output}")

    # Print summary
    if len(results) == 0:
        print(f"\nNo duplicates found above {threshold*100:.0f}% threshold.")
    else:
        print(f"\nFound {len(results)} duplicate pair(s).")

    return results


def confirm_delete(filepath):
    """Confirm and delete a file."""
    basename = os.path.basename(filepath)
    confirm = input(f"\n⚠️  Really delete '{basename}'? Type 'yes' to confirm: ").strip().lower()
    if confirm == 'yes':
        try:
            os.remove(filepath)
            print(f"✓ Deleted: {basename}")
            return True
        except Exception as e:
            print(f"✗ Error deleting file: {e}")
            return False
    else:
        print("Deletion cancelled.")
        return False


def play_audio_pygame(filepath):
    """Play audio file using pygame."""
    try:
        pygame.mixer.music.load(filepath)
        pygame.mixer.music.play()
        return True
    except Exception as e:
        print(f"✗ Error playing file: {e}")
        return False


def interactive_review(duplicates):
    """Interactive review of duplicates with audio playback."""

    if not duplicates:
        print("\nNo duplicates to review.")
        return

    pygame.mixer.init()

    deleted_files = set()

    try:
        for idx, dup in enumerate(duplicates, 1):
            # Skip if either file was already deleted
            if dup['fileA'] in deleted_files or dup['fileB'] in deleted_files:
                continue

            message = ""  # Collect output messages here

            while True:
                # Clear console to keep header at top
                os.system('cls' if os.name == 'nt' else 'clear')

                print(f"\n{'='*70}")
                print(f"Duplicate Pair {idx}/{len(duplicates)} - Similarity: {dup['score']*100:.2f}%")
                print(f"{'='*70}")
                print(f"[A] {dup['fileA']}")
                print(f"[B] {dup['fileB']}")
                print(f"{'='*70}")

                # Display any messages from previous action
                print(f"\n{message}")

                print("\n[1]Play A  [2]Play B  [Space]Stop  [S]kip  [D]elete A  [X]elete B  [Q]uit")
                print("> ", end='', flush=True)
                choice = get_single_key()
                print(choice)  # Echo the pressed key

                if choice in ('1', 'a'):
                    message = f"▶ Playing: {os.path.basename(dup['fileA'])}"
                    play_audio_pygame(dup['fileA'])

                elif choice in ('2', 'b'):
                    message = f"▶ Playing: {os.path.basename(dup['fileB'])}"
                    play_audio_pygame(dup['fileB'])

                elif choice == ' ':
                    pygame.mixer.music.stop()
                    message = "⏹ Stopped"

                elif choice in ('s', '\r', '\n'):  # s, Enter, or newline
                    pygame.mixer.music.stop()
                    message = "Skipping to next pair..."
                    break

                elif choice == 'd':
                    pygame.mixer.music.stop()
                    if confirm_delete(dup['fileA']):
                        deleted_files.add(dup['fileA'])
                        break
                    else:
                        message = "Deletion cancelled."

                elif choice == 'x':
                    pygame.mixer.music.stop()
                    if confirm_delete(dup['fileB']):
                        deleted_files.add(dup['fileB'])
                        break
                    else:
                        message = "Deletion cancelled."

                elif choice == 'q':
                    pygame.mixer.music.stop()
                    print("\nExiting interactive mode...")
                    return

                else:
                    message = "❌ Invalid command. Try again."

        print(f"\n{'='*70}")
        print("✓ Review complete!")
        if deleted_files:
            print(f"   Deleted {len(deleted_files)} file(s)")
        print(f"{'='*70}")

    finally:
        try:
            pygame.mixer.quit()
        except:
            pass


def main():
    parser = argparse.ArgumentParser(
        description="Detect duplicate audio files using Chromaprint fingerprints (fpcalc).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s audio1.mp3 audio2.mp3 audio3.mp3
  %(prog)s --threshold 0.90 /path/to/music/
  %(prog)s --interactive --threshold 0.70 *.mp3
        """
    )
    parser.add_argument("paths", nargs='+',
                        help="Files or directories to scan (directories are scanned recursively)")
    parser.add_argument("--fpcalc",
                        help="Path to fpcalc.exe (optional, auto-detected by default)")
    parser.add_argument("--threshold", type=float, default=0.65,
                        help="Similarity threshold (0.0-1.0) to report duplicates (default: 0.65)")
    parser.add_argument("--extensions", type=str, default=".mp3,.wav,.flac,.m4a,.ogg,.wma",
                        help="Comma-separated list of file extensions to scan (default: .mp3,.wav,.flac,.m4a,.ogg,.wma)")
    parser.add_argument("--interactive", "-i", action="store_true",
                        help="Interactive mode to review and delete duplicates")
    parser.add_argument("--debug", action="store_true",
                        help="Enable debug output")
    parser.add_argument("--same-folder", action="store_true",
                        help="Only match duplicates within the same directory")
    parser.add_argument("--csv", type=str,
                        help="Path to CSV file for exporting all comparisons")
    parser.add_argument("--use-offset", action="store_true",
                        help="Enable offset comparison using ±min(len1, len2) range")
    parser.add_argument("--workers", "-j", type=int, default=None,
                        help="Number of parallel workers (default: number of CPU cores)")
    args = parser.parse_args()

    # Build file list
    exts = [e.strip().lower() for e in args.extensions.split(',') if e.strip()]
    files = []

    for p in args.paths:
        if os.path.isdir(p):
            for root, dirs, filenames in os.walk(p):
                for fn in filenames:
                    if any(fn.lower().endswith(ext) for ext in exts):
                        files.append(os.path.join(root, fn))
        elif os.path.isfile(p):
            files.append(p)
        else:
            print(f"Warning: Path not found: {p}")

    if args.debug:
        print(f"Files to scan: {files}")

    if len(files) < 2:
        print("Error: Need at least two audio files to compare.")
        sys.exit(1)

    print(f"Found {len(files)} audio file(s) to compare.")

    duplicates = find_duplicates(files,
                   fpcalc_path=args.fpcalc,
                   threshold=args.threshold,
                   debug=args.debug,
                   csv_output=args.csv,
                   same_folder=args.same_folder,
                   use_offset=args.use_offset,
                   workers=args.workers)

    # Interactive review of duplicates (only if --interactive flag is set)
    if args.interactive and duplicates:
        # Sort duplicates by score (highest similarity first)
        duplicates.sort(key=lambda x: x['score'], reverse=True)
        interactive_review(duplicates)


if __name__ == '__main__':
    main()
