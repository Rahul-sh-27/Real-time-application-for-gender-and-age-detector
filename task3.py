import numpy as np
import librosa, soundfile as sf

def analyze(path):
    try:
        y, sr = sf.read(path, always_2d=False)
    except Exception as e:
        return f"Error reading audio: {e}"

    if y is None or len(y) == 0:
        return "Invalid audio."
    if y.ndim > 1:
        y = y.mean(axis=1)

    # Estimate pitch (fundamental frequency)
    f0_series, _, _ = librosa.pyin(y, fmin=75, fmax=300, sr=sr)
    if f0_series is None:
        return "Could not estimate pitch."
    f0_vals = f0_series[~np.isnan(f0_series)]
    f0 = float(np.median(f0_vals)) if len(f0_vals) > 0 else 0.0

    # Gate: reject female voices if pitch too high
    if f0 > 190:
        return "Upload male voice."

    # Age heuristic (tempo + RMS energy)
    tempo = float(librosa.beat.tempo(y=y, sr=sr)[0])
    rms = float(np.mean(librosa.feature.rms(y=y)))
    age = int(np.clip(10 + (120 - tempo) * 0.6 + (0.3 - rms) * 100, 18, 90))

    if age > 60:
        sc = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
        emotion = "happy" if sc > 2000 else "sad"
        return f"Age: {age}\nSenior Citizen: YES\nEmotion: {emotion}"
    else:
        return f"Age: {age}"
