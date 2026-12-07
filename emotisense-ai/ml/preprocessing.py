"""Audio preprocessing and multi-dataset (RAVDESS, TESS, EMO-DB) ingestion using Librosa."""
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import librosa
import numpy as np
import soundfile as sf

EMOTIONS = ["Happy", "Sad", "Angry", "Neutral", "Fearful", "Disgust", "Surprised", "Calm"]
TARGET_SR = 22050
TARGET_DURATION = 3.0
TARGET_SAMPLES = int(TARGET_SR * TARGET_DURATION)

RAVDESS_MAP = {
    "01": "Neutral", "02": "Calm", "03": "Happy", "04": "Sad",
    "05": "Angry", "06": "Fearful", "07": "Disgust", "08": "Surprised",
}
EMODB_MAP = {
    "W": "Angry", "L": "Calm", "E": "Disgust", "A": "Fearful",
    "F": "Happy", "T": "Sad", "N": "Neutral",
}
TESS_MAP = {
    "happy": "Happy", "sad": "Sad", "angry": "Angry", "neutral": "Neutral",
    "fear": "Fearful", "fearful": "Fearful", "disgust": "Disgust",
    "ps": "Surprised", "surprised": "Surprised", "calm": "Calm",
}


def parse_label_and_speaker(file_path: Path) -> Optional[Tuple[str, str, str]]:
    stem = file_path.stem
    m_rav = re.match(r"^(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})$", stem)
    if m_rav and m_rav.group(3) in RAVDESS_MAP:
        return RAVDESS_MAP[m_rav.group(3)], f"RAVDESS_ACTOR_{m_rav.group(7)}", "RAVDESS"

    m_emo = re.match(r"^(\d{2})[a-z]\d{2}([WLEAFTN])[a-z]?$", stem, re.IGNORECASE)
    if m_emo and m_emo.group(2).upper() in EMODB_MAP:
        return EMODB_MAP[m_emo.group(2).upper()], f"EMODB_SPK_{m_emo.group(1)}", "EMO-DB"

    m_tess = re.match(r"^(OAF|YAF)_[a-z]+_([a-z_]+)$", stem, re.IGNORECASE)
    if m_tess and m_tess.group(2).lower() in TESS_MAP:
        return TESS_MAP[m_tess.group(2).lower()], f"TESS_{m_tess.group(1).upper()}", "TESS"

    for key, emo in TESS_MAP.items():
        if key != "ps" and (key in stem.lower() or key in file_path.parent.name.lower()):
            return emo, f"SPK_{stem[:8]}", "Custom"
    return None


def load_and_preprocess_audio(source) -> Tuple[np.ndarray, int, float]:
    """Loads WAV audio, converts to mono 22050Hz, trims silence, normalizes, and pads/truncates to 3.0s."""
    y, sr = librosa.load(source, sr=TARGET_SR, mono=True)
    duration = float(len(y) / sr)
    if duration < 0.25 or duration > 30.0:
        raise ValueError(f"Invalid audio duration ({duration:.2f}s). Must be between 0.25s and 30.0s.")

    y_trimmed, _ = librosa.effects.trim(y, top_db=25)
    if len(y_trimmed) < int(TARGET_SR * 0.15):
        y_trimmed = y

    peak = float(np.max(np.abs(y_trimmed)))
    if peak < 1e-5:
        raise ValueError("Audio signal is silent.")
    y_norm = (y_trimmed / peak) * 0.89

    if len(y_norm) >= TARGET_SAMPLES:
        start = (len(y_norm) - TARGET_SAMPLES) // 2
        y_fixed = y_norm[start : start + TARGET_SAMPLES]
    else:
        pad_total = TARGET_SAMPLES - len(y_norm)
        pad_left = pad_total // 2
        y_fixed = np.pad(y_norm, (pad_left, pad_total - pad_left), mode="constant")

    return y_fixed.astype(np.float32), TARGET_SR, duration


def scan_dataset_directory(datasets_root: Path) -> Dict:
    wavs = sorted(datasets_root.rglob("*.wav")) if datasets_root.exists() else []
    counts = {e: 0 for e in EMOTIONS}
    speakers = set()
    valid = 0
    invalid = 0
    for wav in wavs:
        parsed = parse_label_and_speaker(wav)
        if not parsed:
            invalid += 1
            continue
        try:
            info = sf.info(str(wav))
            if 0.25 <= info.duration <= 30.0:
                counts[parsed[0]] += 1
                speakers.add(parsed[1])
                valid += 1
            else:
                invalid += 1
        except Exception:
            invalid += 1
    return {
        "totalFiles": len(wavs),
        "validFiles": valid,
        "invalidFiles": invalid,
        "uniqueSpeakers": len(speakers),
        "emotionDistribution": [{"emotion": k, "count": v} for k, v in counts.items()],
    }
