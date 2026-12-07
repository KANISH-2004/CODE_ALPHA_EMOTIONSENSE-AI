"""Inference wrapper loading saved Keras model artifacts for speech emotion prediction."""
import io
from pathlib import Path
from typing import Dict, List
import numpy as np
import tensorflow as tf

from feature_extraction import extract_speech_features
from preprocessing import EMOTIONS, load_and_preprocess_audio


class EmotionPredictor:
    def __init__(self, models_dir: Path):
        self.models_dir = models_dir
        self._models: Dict[str, tf.keras.Model] = {}
        self._load_all()

    def _load_all(self):
        mapping = {
            "CNN": "cnn_emotion_model.keras",
            "LSTM": "lstm_emotion_model.keras",
            "CNN-LSTM": "cnn_lstm_emotion_model.keras",
        }
        for name, filename in mapping.items():
            path = self.models_dir / filename
            if path.exists():
                self._models[name] = tf.keras.models.load_model(str(path))

    def available_models(self) -> List[str]:
        return list(self._models.keys())

    def predict_bytes(self, audio_bytes: bytes, model_name: str = "CNN-LSTM") -> Dict:
        if not self._models:
            raise RuntimeError("No trained Keras model artifacts found in ml/saved_models/.")
        chosen = model_name if model_name in self._models else next(iter(self._models.keys()))
        y, sr, duration = load_and_preprocess_audio(io.BytesIO(audio_bytes))
        feats = extract_speech_features(y, sr)
        inp = np.expand_dims(feats["sequence"], axis=0)
        probs = self._models[chosen].predict(inp, verbose=0)[0]
        ranked = sorted(
            [{"emotion": EMOTIONS[i], "probability": round(float(probs[i]), 4)} for i in range(len(EMOTIONS))],
            key=lambda x: x["probability"],
            reverse=True,
        )
        return {
            "predicted_emotion": ranked[0]["emotion"],
            "confidence": ranked[0]["probability"],
            "probabilities": ranked,
            "model_name": chosen,
            "duration": round(duration, 3),
            "sample_rate": sr,
        }
