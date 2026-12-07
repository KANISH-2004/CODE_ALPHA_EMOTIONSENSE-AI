"""Speech acoustic feature extraction pipeline using Librosa (MFCC, Mel, Chroma, Spectral & RMS)."""
import librosa
import numpy as np


def extract_speech_features(y: np.ndarray, sr: int = 22050, max_frames: int = 128) -> np.ndarray:
    """
    Extracts an aligned temporal feature matrix (T, F) combining:
    MFCC (40), Chroma (12), Spectral Contrast (7), Centroid (1), Rolloff (1), ZCR (1), RMS (1).
    """
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    mel = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=sr, n_mels=64))
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr) / 4000.0
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr) / 8000.0
    zcr = librosa.feature.zero_crossing_rate(y=y)
    rms = librosa.feature.rms(y=y)
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr)

    stacked = np.vstack([mfcc, chroma, contrast, centroid, rolloff, zcr, rms])  # (63, T)
    if stacked.shape[1] < max_frames:
        pad = max_frames - stacked.shape[1]
        stacked = np.pad(stacked, ((0, 0), (0, pad)), mode="constant")
    else:
        stacked = stacked[:, :max_frames]

    return {
        "sequence": stacked.T.astype(np.float32),  # (128, 63)
        "mfcc": mfcc,
        "mel_db": mel,
        "rms": rms.flatten(),
    }
