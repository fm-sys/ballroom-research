import numpy as np
from madmom.features.downbeats import RNNDownBeatProcessor, DBNDownBeatTrackingProcessor
from madmom.features.onsets import RNNOnsetProcessor, OnsetPeakPickingProcessor


class AudioFeatureExtractor:
    """
    Klasse zur effizienten Feature-Extraktion mit wiederverwendbaren Prozessoren.
    Die RNN-Modelle werden nur einmal geladen und können für mehrere Dateien verwendet werden.
    """

    def __init__(self):
        """Initialisiert alle Prozessoren."""
        # Downbeat/Beat Prozessoren
        self.rnn_downbeat_processor = RNNDownBeatProcessor()
        self.dbn_downbeat_processor = DBNDownBeatTrackingProcessor(
            beats_per_bar=[3, 4],
            fps=100,
            #min_bpm=80, # langsamsteer tanz - slow walz: >84 (+etwas Puffer)
            #max_bpm=185 # schnellster tanz - viennese waltz: <180 (+etwas Puffer)
                        # => durch die Beschränkung werden halftime/doubletime Fehler reduziert (oder erzwungen?)
        )

        # Onset Prozessoren
        self.rnn_onset_processor = RNNOnsetProcessor()
        self.onset_peak_processor = OnsetPeakPickingProcessor(
            threshold=0.2,
            fps=100,
            pre_max=0.01,
            post_max=0.01
        )

    def extract_features(self, audio_file):
        """
        Extrahiert alle relevanten Audio-Features zur Tanzstil-Klassifikation.

        Args:
            audio_file: Pfad zur Audio-Datei

        Returns:
            dict mit folgenden Features:
            - meter: Taktart als String (z.B. "4/4", "3/4")
            - bpm: Tempo in Beats per Minute
            - onset_density: Anzahl Onsets pro Beat
            - position_variance: Varianz der Onset-Positionen innerhalb des Beats
            - beat_strength: Durchschnittliche Beat-Aktivierung
            - downbeat_strength: Relativer Unterschied Downbeat vs. normale Beats
            - onbeat_ratio: Anteil (Onbeat + Halfbeat) an allen Onsets
            - beat_pos_*: Normalisierte Verteilung über 16tel-Subdivisionen (1,1e,1+,1a,...,4a)
        """
        # Downbeat/Beat Aktivierungen (shape: frames x 2)
        downbeat_act = self.rnn_downbeat_processor(audio_file)

        # Channel 0 = Beat, Channel 1 = Downbeat Wahrscheinlichkeit (laut madmom Doku)
        beat_act = downbeat_act[:, 0]
        downbeat_prob_act = downbeat_act[:, 1]

        # Sequenz aller Beats + Downbeat Flags
        seq = self.dbn_downbeat_processor(downbeat_act)

        beat_times = [t for t, flag in seq]  # alle Beats
        downbeat_times = [t for t, flag in seq if flag == 1]  # nur Downbeats

        # Meter Abschätzung
        meter = "Unknown"
        if len(downbeat_times) >= 2:
            downbeat_intervals = np.diff(downbeat_times)
            beat_intervals = np.diff(beat_times)
            if len(beat_intervals) > 0:
                median_beat = np.median(beat_intervals)
                meter = np.round(np.median(downbeat_intervals / median_beat))


        # BPM aus Beat-Zeiten
        bpm = None
        if len(beat_times) >= 2:
            intervals = np.diff(beat_times)
            bpm = 60.0 / np.median(intervals)

        # Onsets
        onset_act = self.rnn_onset_processor(audio_file)
        onset_times = self.onset_peak_processor(onset_act)

        # Analysiere Onset-Positionen RELATIV ZUM TAKT
        all_positions = []

        # 16 Positionen für 4/4: 1, 1e, 1+, 1a, 2, 2e, ..., 4a
        # 12 Positionen für 3/4: 1, 1e, 1+, 1a, 2, 2e, 2+, 2a, 3, 3e, 3+, 3a
        beat_position_counts = {
            '1':   0,
            '1e':  0,
            '1+':  0,
            '1a':  0,
            '2':   0,
            '2e':  0,
            '2+':  0,
            '2a':  0,
            '3':   0,
            '3e':  0,
            '3+':  0,
            '3a':  0,
            '4':   0,
            '4e':  0,
            '4+':  0,
            '4a':  0,
        }

        # Position Mapping abhängig von Taktart
        if meter == 4:
            position_mapping = [
                (0.0000, '1'),  (0.0625, '1e'), (0.1250, '1+'), (0.1875, '1a'),
                (0.2500, '2'),  (0.3125, '2e'), (0.3750, '2+'), (0.4375, '2a'),
                (0.5000, '3'),  (0.5625, '3e'), (0.6250, '3+'), (0.6875, '3a'),
                (0.7500, '4'),  (0.8125, '4e'), (0.8750, '4+'), (0.9375, '4a')
            ]
        elif meter == 3:
            position_mapping = [
                (0.0000, '1'),  (0.0833, '1e'), (0.1667, '1+'), (0.2500, '1a'),
                (0.3333, '2'),  (0.4167, '2e'), (0.5000, '2+'), (0.5833, '2a'),
                (0.6667, '3'),  (0.7500, '3e'), (0.8333, '3+'), (0.9167, '3a')
            ]
        else:
            position_mapping = []  # Falls Meter unbekannt

        # Iteriere über TAKTE (Downbeat zu Downbeat)
        for i in range(len(downbeat_times) - 1):
            bar_start = downbeat_times[i]
            bar_end = downbeat_times[i + 1]
            bar_duration = bar_end - bar_start

            # Alle Onsets in diesem Takt
            onsets = onset_times[
                (onset_times >= bar_start) &
                (onset_times < bar_end)
            ]

            for onset in onsets:
                # Position relativ zum TAKT (0.0 = Downbeat, 1.0 = nächster Downbeat)
                pos = (onset - bar_start) / bar_duration
                all_positions.append(pos)


                # Finde nächste 16tel-Position (gewichtet mit Onset-Stärke)
                if position_mapping:
                    min_dist = float('inf')
                    closest_label = None
                    for target_pos, label in position_mapping:
                        dist = abs(pos - target_pos)
                        if dist < min_dist:
                            min_dist = dist
                            closest_label = label

                    if closest_label:
                        frame_idx = int(onset * 100)  # fps=100
                        onset_strength = 0.0
                        if 0 <= frame_idx < len(onset_act):
                            onset_strength = float(onset_act[frame_idx])
                        beat_position_counts[closest_label] += onset_strength

        # Berechne Basis-Metriken
        total_onsets = len(all_positions)
        onset_density = total_onsets / len(beat_times) if len(beat_times) > 0 else 0

        # Position Variance: durchschnittliche Distanz zur nächsten 16tel-Position
        # (misst rhythmische Präzision - niedrig = präzise, hoch = weniger strukturiert)
        position_deviations = []
        for pos in all_positions:
            if position_mapping:
                min_dist = min(abs(pos - target_pos) for target_pos, _ in position_mapping)
                position_deviations.append(min_dist)
        position_variance = np.mean(position_deviations) if position_deviations else 0

        # 1. Beat Strength (durchschnittliche Aktivierung an Beat-Positionen)
        beat_activations = []
        for beat_time in beat_times:
            frame_idx = int(beat_time * 100)  # fps=100
            if 0 <= frame_idx < len(beat_act):
                beat_activations.append(beat_act[frame_idx])
        beat_strength = np.mean(beat_activations) if beat_activations else 0

        # 2. Downbeat Strength (durchschnittliche Aktivierung an Downbeat-Positionen)
        downbeat_activations = []
        for downbeat_time in downbeat_times:
            frame_idx = int(downbeat_time * 100)
            if 0 <= frame_idx < len(downbeat_prob_act):
                downbeat_activations.append(downbeat_prob_act[frame_idx])
        downbeat_strength = np.mean(downbeat_activations) if downbeat_activations else 0

        # 3. On-Beat vs Off-Beat Ratio (basierend auf beat_position_counts)
        onbeat_weight = beat_position_counts.get('1', 0) + beat_position_counts.get('2', 0) + beat_position_counts.get('3', 0) + beat_position_counts.get('4', 0)
        total_weight = sum(beat_position_counts.values())
        onbeat_ratio = onbeat_weight / total_weight if total_weight > 0 else 0.5

        # 4. Normalisiere Beat-Position-Counts zu Wahrscheinlichkeiten (mit Gewichten)
        total_onset_weight = sum(beat_position_counts.values())
        beat_position_probs = {}
        for pos_label, weight in beat_position_counts.items():
            beat_position_probs[f'beat_pos_{pos_label}'] = weight / total_onset_weight if total_onset_weight > 0 else 0

        return {
            'meter': meter,
            'bpm': bpm,
            'onset_density': onset_density,
            'position_variance': position_variance,
            'beat_strength': beat_strength,
            'downbeat_strength': downbeat_strength,
            'onbeat_ratio': onbeat_ratio,
            'beat_pos_1': beat_position_probs.get('beat_pos_1', 0),
            'beat_pos_1e': beat_position_probs.get('beat_pos_1e', 0),
            'beat_pos_1+': beat_position_probs.get('beat_pos_1+', 0),
            'beat_pos_1a': beat_position_probs.get('beat_pos_1a', 0),
            'beat_pos_2': beat_position_probs.get('beat_pos_2', 0),
            'beat_pos_2e': beat_position_probs.get('beat_pos_2e', 0),
            'beat_pos_2+': beat_position_probs.get('beat_pos_2+', 0),
            'beat_pos_2a': beat_position_probs.get('beat_pos_2a', 0),
            'beat_pos_3': beat_position_probs.get('beat_pos_3', 0),
            'beat_pos_3e': beat_position_probs.get('beat_pos_3e', 0),
            'beat_pos_3+': beat_position_probs.get('beat_pos_3+', 0),
            'beat_pos_3a': beat_position_probs.get('beat_pos_3a', 0),
            'beat_pos_4': beat_position_probs.get('beat_pos_4', 0),
            'beat_pos_4e': beat_position_probs.get('beat_pos_4e', 0),
            'beat_pos_4+': beat_position_probs.get('beat_pos_4+', 0),
            'beat_pos_4a': beat_position_probs.get('beat_pos_4a', 0),
        }


# -------------------------------------------------------------
# Example usage
# -------------------------------------------------------------
if __name__ == "__main__":
    test_files = [
        ("schlagzeug.mp3", "Drum Pattern"),
    ]

    # Instanziiere Extractor einmalig für bessere Performance
    extractor = AudioFeatureExtractor()

    for audio, label in test_files:
        print(f"\n{'='*60}")
        print(f"Analysiere: {audio} ({label})")
        print('='*60)

        features = extractor.extract_features(audio)

        print(f"\nBASIC FEATURES:")
        print(f"  Meter: {features['meter']}")
        print(f"  BPM: {features['bpm']:.1f}")
        print(f"\nRHYTHMIC PATTERN:")
        print(f"  Onset Density: {features['onset_density']:.2f}")
        print(f"  Position Variance: {features['position_variance']:.3f}")
        print(f"\nNEW TEMPORAL FEATURES:")
        print(f"  Beat Strength: {features['beat_strength']:.3f}")
        print(f"  Downbeat Strength: {features['downbeat_strength']:.3f}")
        print(f"  On-Beat Ratio: {features['onbeat_ratio']:.3f}")
        print(f"\nDETAILED BEAT POSITIONS (16th: 1 e + a 2 e + a 3 e + a 4 e + a):")
        print(f"  Position 1:   {features['beat_pos_1']:.3f}")
        print(f"  Position 1e:  {features['beat_pos_1e']:.3f}")
        print(f"  Position 1+:  {features['beat_pos_1+']:.3f}")
        print(f"  Position 1a:  {features['beat_pos_1a']:.3f}")
        print(f"  Position 2:   {features['beat_pos_2']:.3f}")
        print(f"  Position 2e:  {features['beat_pos_2e']:.3f}")
        print(f"  Position 2+:  {features['beat_pos_2+']:.3f}")
        print(f"  Position 2a:  {features['beat_pos_2a']:.3f}")
        print(f"  Position 3:   {features['beat_pos_3']:.3f}")
        print(f"  Position 3e:  {features['beat_pos_3e']:.3f}")
        print(f"  Position 3+:  {features['beat_pos_3+']:.3f}")
        print(f"  Position 3a:  {features['beat_pos_3a']:.3f}")
        print(f"  Position 4:   {features['beat_pos_4']:.3f}")
        print(f"  Position 4e:  {features['beat_pos_4e']:.3f}")
        print(f"  Position 4+:  {features['beat_pos_4+']:.3f}")
        print(f"  Position 4a:  {features['beat_pos_4a']:.3f}")
