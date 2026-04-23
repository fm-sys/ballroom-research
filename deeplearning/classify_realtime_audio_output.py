import pyaudiowpatch as pyaudio
import time
import wave
from pathlib import Path

# Import spectrogram generation and model prediction functions
from spectrogram import audio_to_spectrogram_image, DEFAULT_DURATION, DEFAULT_SR, DEFAULT_IMG_SIZE
from train_model import predict_single_image_average

DURATION = 6.0
CHUNK_SIZE = 512

filename = "temp_loopback_record.wav"
spectrogram_filename = "temp_spectrogram.png"
model_path = "models/finetuned_densenet121_ballroom.pth"
use_mic_instead_of_loopback = False

# Class names for Ballroom dataset (sorted by name)
CLASS_NAMES = ['cha-cha', 'jive', 'paso-doble', 'quickstep', 'rumba', 'samba', 'slow-waltz', 'slowfox', 'tango', 'viennese-waltz']

def record_audio(duration=DEFAULT_DURATION):
    """
    Record audio from default output device (loopback) or microphone.

    Args:
        duration: Recording duration in seconds

    Returns:
        str: Path to recorded WAV file
    """
    with pyaudio.PyAudio() as p:
        """
        Create PyAudio instance via context manager.
        """
        input_device = None

        if use_mic_instead_of_loopback:
            # Use default input device (microphone)
            try:
                input_device = p.get_default_input_device_info()
            except IOError:
                print("No default input device found. Exiting...")
                exit()

        else:
            # Use loopback device (system audio output)
            try:
                # Get default WASAPI info
                wasapi_info = p.get_host_api_info_by_type(pyaudio.paWASAPI)
            except OSError:
                print("Looks like WASAPI is not available on the system. Exiting...")
                exit()

            # Get default WASAPI speakers
            default_speakers = p.get_device_info_by_index(wasapi_info["defaultOutputDevice"])

            if not default_speakers["isLoopbackDevice"]:
                for loopback in p.get_loopback_device_info_generator():
                    """
                    Try to find loopback device with same name(and [Loopback suffix]).
                    Unfortunately, this is the most adequate way at the moment.
                    """
                    if default_speakers["name"] in loopback["name"]:
                        input_device = loopback
                        break
                else:
                    print("Default loopback output device not found.\n\nRun `python -m pyaudiowpatch` to check available devices.\nExiting...\n")
                    exit()

        print(f"Recording from: ({input_device['index']}){input_device['name']}")

        wave_file = wave.open(filename, 'wb')
        wave_file.setnchannels(input_device["maxInputChannels"])
        wave_file.setsampwidth(pyaudio.get_sample_size(pyaudio.paInt24))
        wave_file.setframerate(int(input_device["defaultSampleRate"]))

        def callback(in_data, frame_count, time_info, status):
            """Write frames and return PA flag"""
            wave_file.writeframes(in_data)
            return (in_data, pyaudio.paContinue)

        with p.open(format=pyaudio.paInt24,
                    channels=input_device["maxInputChannels"],
                    rate=int(input_device["defaultSampleRate"]),
                    frames_per_buffer=CHUNK_SIZE,
                    input=True,
                    input_device_index=input_device["index"],
                    stream_callback=callback
                    ) as stream:
            """
            Open a PA stream via context manager.
            After leaving the context, everything will
            be correctly closed(Stream, PyAudio manager)
            """
            print(f"Recording {duration} seconds of audio...", end="")
            time.sleep(duration)  # Blocking execution while recording

        wave_file.close()
        print(f"Audio saved to: {filename}")

    return filename


def classify_audio(audio_file, model_path, class_names=None, num_classes=10):
    """
    Convert audio to spectrogram and classify it.

    Args:
        audio_file: Path to audio file (WAV)
        model_path: Path to trained model weights
        class_names: List of class names
        num_classes: Number of classes

    Returns:
        dict: Prediction results
    """
    print("Generating spectrogram...", end="")

    # Generate spectrogram from audio
    img = audio_to_spectrogram_image(
        audio_file=audio_file,
        sr=DEFAULT_SR,
        duration=DEFAULT_DURATION,
        img_size=DEFAULT_IMG_SIZE,
        offset=0.0,
        full_audio=False
    )

    # Save spectrogram temporarily
    img.save(spectrogram_filename)
    print(f"Spectrogram saved to: {spectrogram_filename}")

    # Classify the spectrogram
    print("Classifying audio...")
    result = predict_single_image_average(
        model_path=model_path,
        image_path=spectrogram_filename,
        num_classes=num_classes,
        crop_size=224,
        class_names=class_names,
        overlap=0.5
    )

    return result


def print_results(result):
    """
    Print classification results in a readable format.

    Args:
        result: Prediction result dictionary
    """
    print("\n" + "=" * 60)
    print("CLASSIFICATION RESULTS")
    print("=" * 60)
    print(f"\nPredicted Class: {result['class_name']}")
    print(f"Confidence: {result['confidence']*100:.2f}%")
    print(f"Windows analyzed: {result.get('num_windows', 1)}")

    print("\nAll class probabilities:")
    sorted_probs = sorted(
        result['probabilities'].items(),
        key=lambda x: x[1],
        reverse=True
    )
    for class_name, prob in sorted_probs:
        bar_length = int(prob * 40)
        bar = "█" * bar_length + "░" * (40 - bar_length)
        print(f"  {class_name:15s} {bar} {prob*100:5.2f}%")
    print("=" * 60)


if __name__ == "__main__":
    print("=" * 60)
    print("REAL-TIME AUDIO CLASSIFICATION")
    print("=" * 60)

    # Check if model exists
    if not Path(model_path).exists():
        print(f"\nError: Model file not found: {model_path}")
        print("Please train a model first or adjust the model_path variable.")
        exit(1)

    while True:
        # Record audio from system output
        audio_file = record_audio(duration=DEFAULT_DURATION)

        # Classify the recorded audio
        result = classify_audio(
            audio_file=audio_file,
            model_path=model_path,
            class_names=CLASS_NAMES,
            num_classes=len(CLASS_NAMES)
        )

        # Display results
        print_results(result)

    # Cleanup option (uncomment to remove temporary files)
    # os.remove(filename)
    # os.remove(spectrogram_filename)
    print("\nDone!")
