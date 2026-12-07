"""Model evaluation script generating confusion matrix, classification report, and model comparisons."""
import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from preprocessing import EMOTIONS
from train_cnn import load_dataset_tensors


def evaluate_saved_models(base_dir: Path):
    X, y, _ = load_dataset_tensors(base_dir / "datasets")
    model_files = {
        "CNN": base_dir / "saved_models" / "cnn_emotion_model.keras",
        "LSTM": base_dir / "saved_models" / "lstm_emotion_model.keras",
        "CNN-LSTM": base_dir / "saved_models" / "cnn_lstm_emotion_model.keras",
    }

    reports = {}
    for name, path in model_files.items():
        if not path.exists():
            continue
        model = tf.keras.models.load_model(str(path))
        probs = model.predict(X, verbose=0)
        preds = np.argmax(probs, axis=1)
        acc = float(accuracy_score(y, preds))
        prec, rec, f1, _ = precision_recall_fscore_support(y, preds, average="weighted", zero_division=0)
        cm = confusion_matrix(y, preds, labels=list(range(len(EMOTIONS)))).tolist()
        reports[name] = {
            "accuracy": round(acc, 4),
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1_score": round(float(f1), 4),
            "confusion_matrix": cm,
            "classification_report": classification_report(
                y, preds, target_names=EMOTIONS, output_dict=True, zero_division=0
            ),
        }

    out_path = base_dir / "saved_models" / "evaluation_report.json"
    out_path.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    return reports


if __name__ == "__main__":
    evaluate_saved_models(Path(__file__).resolve().parent)
