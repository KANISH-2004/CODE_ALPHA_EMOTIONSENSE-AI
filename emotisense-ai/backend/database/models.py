"""SQLAlchemy ORM models for EMOTISENSE AI (SQLite)."""
from datetime import datetime, timezone
from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()


class AudioRecord(db.Model):
    __tablename__ = "AudioRecords"

    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    filename = db.Column(db.String(255), nullable=False)
    duration = db.Column(db.Float, nullable=False)
    sample_rate = db.Column(db.Integer, nullable=False)
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc), nullable=False)


class Prediction(db.Model):
    __tablename__ = "Predictions"

    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    audio_id = db.Column(db.Integer, db.ForeignKey("AudioRecords.id", ondelete="SET NULL"), nullable=True)
    filename = db.Column(db.String(255), nullable=False)
    predicted_emotion = db.Column(db.String(32), nullable=False)
    confidence = db.Column(db.Float, nullable=False)
    probabilities_json = db.Column(db.Text, nullable=False)
    model_name = db.Column(db.String(32), nullable=False)
    processing_time = db.Column(db.Float, nullable=False)
    source_type = db.Column(db.String(16), default="upload", nullable=False)
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc), nullable=False)


class ModelMetric(db.Model):
    __tablename__ = "ModelMetrics"

    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    model_name = db.Column(db.String(32), unique=True, nullable=False)
    accuracy = db.Column(db.Float, nullable=False)
    precision = db.Column(db.Float, nullable=False)
    recall = db.Column(db.Float, nullable=False)
    f1_score = db.Column(db.Float, nullable=False)
    confusion_matrix_json = db.Column(db.Text, nullable=False)
    trained_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc), nullable=False)


class TrainingHistory(db.Model):
    __tablename__ = "TrainingHistory"

    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    model_name = db.Column(db.String(32), nullable=False, index=True)
    epoch = db.Column(db.Integer, nullable=False)
    training_accuracy = db.Column(db.Float, nullable=False)
    validation_accuracy = db.Column(db.Float, nullable=False)
    training_loss = db.Column(db.Float, nullable=False)
    validation_loss = db.Column(db.Float, nullable=False)
