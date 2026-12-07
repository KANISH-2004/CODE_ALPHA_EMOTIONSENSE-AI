"""Flask REST API for EMOTISENSE AI (Python local backend)."""
import io
import json
import os
import time
from pathlib import Path
from flask import Flask, jsonify, request
from flask_cors import CORS
from werkzeug.utils import secure_filename

from database.models import AudioRecord, ModelMetric, Prediction, TrainingHistory, db

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from ml.predict import EmotionPredictor
from ml.preprocessing import scan_dataset_directory

app = Flask(__name__)
CORS(app)

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "emotisense.db"
DATASETS_DIR = BASE_DIR / "ml" / "datasets"
MODELS_DIR = BASE_DIR / "ml" / "saved_models"

app.config["SQLALCHEMY_DATABASE_URI"] = f"sqlite:///{DB_PATH}"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
app.config["MAX_CONTENT_LENGTH"] = 15 * 1024 * 1024  # 15 MB

db.init_app(app)
predictor = EmotionPredictor(MODELS_DIR)


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "service": "EMOTISENSE AI Flask Backend",
        "loaded_models": predictor.available_models(),
        "database": "sqlite",
    })


@app.route("/api/predict", methods=["POST"])
def predict_upload():
    if "audio" not in request.files:
        return jsonify({"error": "No audio file uploaded."}), 400
    file = request.files["audio"]
    filename = secure_filename(file.filename or "audio.wav")
    model_name = request.form.get("model_name", "CNN-LSTM")

    t0 = time.perf_counter()
    try:
        result = predictor.predict_bytes(file.read(), model_name=model_name)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    audio_rec = AudioRecord(
        filename=filename,
        duration=result["duration"],
        sample_rate=result["sample_rate"],
    )
    db.session.add(audio_rec)
    db.session.flush()

    pred = Prediction(
        audio_id=audio_rec.id,
        filename=filename,
        predicted_emotion=result["predicted_emotion"],
        confidence=result["confidence"],
        probabilities_json=json.dumps(result["probabilities"]),
        model_name=result["model_name"],
        processing_time=elapsed_ms,
        source_type="upload",
    )
    db.session.add(pred)
    db.session.commit()

    return jsonify({**result, "id": pred.id, "audio_id": audio_rec.id, "processing_time": elapsed_ms})


@app.route("/api/predict/live", methods=["POST"])
def predict_live():
    if "audio" not in request.files:
        return jsonify({"error": "No live microphone audio provided."}), 400
    file = request.files["audio"]
    model_name = request.form.get("model_name", "CNN-LSTM")

    t0 = time.perf_counter()
    try:
        result = predictor.predict_bytes(file.read(), model_name=model_name)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    # Privacy-by-default: do not persist live microphone AudioRecord unless explicitly opted in
    pred = Prediction(
        audio_id=None,
        filename="mic_capture.wav",
        predicted_emotion=result["predicted_emotion"],
        confidence=result["confidence"],
        probabilities_json=json.dumps(result["probabilities"]),
        model_name=result["model_name"],
        processing_time=elapsed_ms,
        source_type="live",
    )
    db.session.add(pred)
    db.session.commit()

    return jsonify({**result, "id": pred.id, "audio_id": None, "processing_time": elapsed_ms, "stored_audio": False})


@app.route("/api/predictions", methods=["GET", "DELETE"])
def predictions_collection():
    if request.method == "DELETE":
        removed = Prediction.query.delete()
        AudioRecord.query.delete()
        db.session.commit()
        return jsonify({"deleted": True, "removed": removed})

    rows = Prediction.query.order_by(Prediction.id.desc()).limit(100).all()
    return jsonify({
        "predictions": [
            {
                "id": r.id,
                "audio_id": r.audio_id,
                "filename": r.filename,
                "predicted_emotion": r.predicted_emotion,
                "confidence": r.confidence,
                "probabilities": json.loads(r.probabilities_json),
                "model_name": r.model_name,
                "processing_time": r.processing_time,
                "source_type": r.source_type,
                "created_at": r.created_at.isoformat(),
            }
            for r in rows
        ]
    })


@app.route("/api/predictions/<int:pred_id>", methods=["GET", "DELETE"])
def prediction_item(pred_id: int):
    row = Prediction.query.get(pred_id)
    if not row:
        return jsonify({"error": "Prediction not found."}), 404
    if request.method == "DELETE":
        db.session.delete(row)
        db.session.commit()
        return jsonify({"deleted": True, "id": pred_id})
    return jsonify({
        "id": row.id,
        "filename": row.filename,
        "predicted_emotion": row.predicted_emotion,
        "confidence": row.confidence,
        "probabilities": json.loads(row.probabilities_json),
        "model_name": row.model_name,
        "processing_time": row.processing_time,
        "created_at": row.created_at.isoformat(),
    })


@app.route("/api/model-metrics", methods=["GET"])
def model_metrics():
    metrics = ModelMetric.query.all()
    history = TrainingHistory.query.order_by(TrainingHistory.model_name, TrainingHistory.epoch).all()
    return jsonify({
        "metrics": [
            {
                "model_name": m.model_name,
                "accuracy": m.accuracy,
                "precision": m.precision,
                "recall": m.recall,
                "f1_score": m.f1_score,
                "confusion_matrix": json.loads(m.confusion_matrix_json),
                "trained_at": m.trained_at.isoformat(),
            }
            for m in metrics
        ],
        "history": [
            {
                "model_name": h.model_name,
                "epoch": h.epoch,
                "training_accuracy": h.training_accuracy,
                "validation_accuracy": h.validation_accuracy,
                "training_loss": h.training_loss,
                "validation_loss": h.validation_loss,
            }
            for h in history
        ],
    })


@app.route("/api/dataset-stats", methods=["GET"])
def dataset_stats():
    return jsonify(scan_dataset_directory(DATASETS_DIR))


if __name__ == "__main__":
    with app.app_context():
        db.create_all()
    port = int(os.environ.get("FLASK_PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False)
