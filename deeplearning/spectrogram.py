import librosa
import numpy as np
from PIL import Image

# Default settings
DEFAULT_SR = 44100
DEFAULT_DURATION = 6.0
DEFAULT_IMG_SIZE = (224, 224)
DEFAULT_DB_MIN = -40.0
DEFAULT_FMAX = 8000
DEFAULT_N_FFT = 2048


def load_and_pad_audio(audio_file, sr=DEFAULT_SR, duration=DEFAULT_DURATION, offset=0.0, load_full=False):
    """
    Load audio file and pad if necessary to match the target duration.

    Args:
        audio_file: Path to the audio file
        sr: Sample rate
        duration: Target duration in seconds (ignored if load_full=True)
        offset: Start time in seconds (default: 0.0, ignored if load_full=True)
        load_full: If True, load the entire audio file (default: False)

    Returns:
        tuple: (audio_array, sample_rate)
    """
    if load_full:
        y, sr = librosa.load(audio_file, sr=sr, mono=True)
    else:
        y, sr = librosa.load(audio_file, sr=sr, duration=duration, offset=offset, mono=True)
        target_len = int(sr * duration)
        if len(y) < target_len:
            y = np.pad(y, (0, target_len - len(y)), mode='constant')
    return y, sr


def compute_mel_spectrogram(y, sr, img_size=DEFAULT_IMG_SIZE, n_fft=DEFAULT_N_FFT, fmax=DEFAULT_FMAX, full_width=False, duration=DEFAULT_DURATION):
    """
    Compute mel spectrogram from audio signal.

    Args:
        y: Audio time series
        sr: Sample rate
        img_size: Tuple (width, height) for output image dimensions
        n_fft: FFT window size
        fmax: Maximum frequency
        full_width: If True, compute full-width spectrogram where each duration segment has width=img_size[0]
        duration: Duration in seconds for each segment (used if full_width=True)

    Returns:
        numpy.ndarray: Mel spectrogram
    """
    n_mels = img_size[1]

    if full_width:
        # Calculate hop_length based on duration to get img_size[0] pixels per segment
        samples_per_segment = int(sr * duration)
        hop_length = int((samples_per_segment - n_fft) / (img_size[0] - 1))
    else:
        hop_length = int((len(y) - n_fft) / (img_size[0] - 1))

    S = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        power=2.0,
        fmax=fmax
    )
    return S


def normalize_spectrogram(S, db_min=DEFAULT_DB_MIN):
    """
    Convert spectrogram to dB scale, clip and normalize to 0..1 range.

    Args:
        S: Mel spectrogram
        db_min: Minimum dB value for clipping

    Returns:
        numpy.ndarray: Normalized spectrogram (0..1)
    """
    S_db = librosa.power_to_db(S, ref=np.max)
    S_db = np.clip(S_db, db_min, 0.0)
    S_norm = (S_db - db_min) / -db_min
    return S_norm


def spectrogram_to_image(S_norm, img_size=DEFAULT_IMG_SIZE, full_width=False):
    """
    Convert normalized spectrogram to grayscale image array.

    Args:
        S_norm: Normalized spectrogram (0..1)
        img_size: Target image size (width, height)
        full_width: If True, don't crop to img_size[0] width

    Returns:
        numpy.ndarray: uint8 image array
    """
    S_img = (S_norm * 255.0).astype(np.uint8)
    S_img = np.flipud(S_img)  # low freq at bottom
    if not full_width:
        S_img = S_img[:, :img_size[0]]  # Ensure exact width
    return S_img


def audio_to_spectrogram_image(audio_file,
                                sr=DEFAULT_SR,
                                duration=DEFAULT_DURATION,
                                img_size=DEFAULT_IMG_SIZE,
                                db_min=DEFAULT_DB_MIN,
                                fmax=DEFAULT_FMAX,
                                n_fft=DEFAULT_N_FFT,
                                offset=0.0,
                                full_audio=False):
    """
    Complete pipeline: Convert audio file to spectrogram image array.

    Args:
        audio_file: Path to audio file
        sr: Sample rate
        duration: Duration in seconds. If full_audio=False, this is the total audio length to load.
                 If full_audio=True, this is the segment duration (each segment will be img_size[0] pixels wide).
        img_size: Output image size (width, height)
        db_min: Minimum dB for clipping
        fmax: Maximum frequency
        n_fft: FFT window size
        offset: Start time in seconds (default: 0.0, ignored if full_audio=True)
        full_audio: If True, create spectrogram of entire audio file with each duration-segment having width=img_size[0]

    Returns:
        PIL.Image: Grayscale spectrogram image
    """
    y, sr = load_and_pad_audio(audio_file, sr, duration, offset, load_full=full_audio)
    S = compute_mel_spectrogram(y, sr, img_size, n_fft, fmax, full_width=full_audio, duration=duration)
    S_norm = normalize_spectrogram(S, db_min)
    S_img = spectrogram_to_image(S_norm, img_size, full_width=full_audio)
    img = Image.fromarray(S_img, mode='L')
    return img


def save_spectrogram(audio_file, output_file,
                     sr=DEFAULT_SR,
                     duration=DEFAULT_DURATION,
                     img_size=DEFAULT_IMG_SIZE,
                     db_min=DEFAULT_DB_MIN,
                     fmax=DEFAULT_FMAX,
                     n_fft=DEFAULT_N_FFT,
                     offset=0.0,
                     full_audio=False):
    """
    Convert audio file to spectrogram and save as image.

    Args:
        audio_file: Path to input audio file
        output_file: Path to output image file
        sr: Sample rate
        duration: Duration in seconds. If full_audio=False, this is the total audio length to load.
                 If full_audio=True, this is the segment duration (each segment will be img_size[0] pixels wide).
        img_size: Output image size (width, height)
        db_min: Minimum dB for clipping
        fmax: Maximum frequency
        n_fft: FFT window size
        offset: Start time in seconds (default: 0.0, ignored if full_audio=True)
        full_audio: If True, create spectrogram of entire audio file with each duration-segment having width=img_size[0]
    """
    img = audio_to_spectrogram_image(audio_file, sr, duration, img_size, db_min, fmax, n_fft, offset, full_audio)
    img.save(output_file)
    print(f"Saved: {output_file}")


if __name__ == "__main__":
    import time

    # Settings for standalone script execution
    INFILE = "audio.mp3"
    OUTFILE = "log_mel_224x224_gray.png"

    print(f"Warmup phase (3 runs)...")
    print("-" * 60)
    for i in range(3):
        save_spectrogram(
            audio_file=INFILE,
            output_file=OUTFILE,
            sr=DEFAULT_SR,
            duration=DEFAULT_DURATION,
            img_size=DEFAULT_IMG_SIZE,
            db_min=DEFAULT_DB_MIN,
            fmax=DEFAULT_FMAX,
            n_fft=DEFAULT_N_FFT,
            offset=0.0
        )
        print(f"Warmup iteration {i+1} completed")

    print("\nStarting measurements...")
    print(f"Running spectrogram generation 10 times...")
    print("-" * 60)

    times = []
    for i in range(10):
        start_time = time.time()

        save_spectrogram(
            audio_file=INFILE,
            output_file=OUTFILE,
            full_audio=True
        )

        elapsed = time.time() - start_time
        times.append(elapsed)
        print(f"Iteration {i+1}: {elapsed:.4f} seconds")

    print("-" * 60)
    print(f"Average time: {np.mean(times):.4f} seconds")
    print(f"Min time: {np.min(times):.4f} seconds")
    print(f"Max time: {np.max(times):.4f} seconds")
    print(f"Total time: {np.sum(times):.4f} seconds")
