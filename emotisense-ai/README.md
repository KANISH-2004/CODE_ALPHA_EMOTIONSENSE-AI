# EMOTISENSE AI — Speech Emotion Recognition System

EMOTISENSE AI is an end-to-end speech emotion recognition system built with real audio signal processing (MFCC, Mel Spectrogram, Chroma, Spectral Centroid, Spectral Rolloff, Zero Crossing Rate, RMS Energy, and Spectral Contrast), trained deep learning architectures (CNN, LSTM, and CNN-LSTM), SQLite persistence, REST APIs, and an interactive React dashboard.

> **Scientific Scope Notice:** EMOTISENSE AI identifies acoustic vocal patterns associated with emotional expression in speech recordings. Confidence scores reflect uncalibrated model softmax probabilities and do not assert scientific certainty about a speaker's actual internal emotional state.

---

## Supported Emotion Classes

`Happy` · `Sad` · `Angry` · `Neutral` · `Fearful` · `Disgust` · `Surprised` · `Calm`

---

## Architecture Overview

- **Live Full-Stack Web App (`server.ts`, `src/`)**: Express REST API + built-in SQLite (`emotisense.db`) + pure TypeScript DSP/FFT/MFCC pipeline + trainable CNN, LSTM, and CNN-LSTM models with saved weight artifacts (`ml/saved_models/*.json`) + Vite React/Tailwind/Recharts frontend on port `3000`.
- **Python / TensorFlow / Flask Implementation (`backend/`, `ml/`)**: Complete Librosa preprocessing, TensorFlow/Keras CNN, LSTM, and CNN-LSTM training scripts, scikit-learn evaluation, and Flask + SQLAlchemy REST API.

---

## Quick Start (Full-Stack Web Application on Windows CMD)

```cmd
:: 1. Install Node.js dependencies
npm install

:: 2. Start the full-stack server (automatically trains & saves CNN, LSTM, CNN-LSTM artifacts on first launch)
npm run dev

:: 3. Open in your browser
start http://localhost:3000
```

## Local Python / TensorFlow / Flask Setup (Windows CMD)

```cmd
:: 1. Create and activate a Python virtual environment
python -m venv venv
venv\Scripts\activate

:: 2. Install Python backend & deep learning dependencies
pip install -r backend\requirements.txt

:: 3. Place RAVDESS, TESS, or EMO-DB WAV folders inside ml\datasets\
::    Supported automatic filename parsers:
::    - RAVDESS: 03-01-05-01-01-01-12.wav
::    - TESS:    OAF_back_happy.wav
::    - EMO-DB:  03a01Fa.wav

:: 4. Train CNN, LSTM, and CNN-LSTM models (speaker-disjoint splits)
python ml\train_cnn.py
python ml\train_lstm.py
python ml\train_cnn_lstm.py

:: 5. Evaluate trained artifacts
python ml\evaluate.py

:: 6. Launch Flask REST API
python backend\app.py
```

---

## REST API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Backend health & loaded trained models |
| `POST` | `/api/predict` | Upload WAV audio or select dataset sample for prediction |
| `POST` | `/api/predict/live` | Live microphone recording analysis (not stored permanently by default) |
| `POST` | `/api/upload-audio` | Upload & validate WAV audio features |
| `GET` | `/api/predictions` | List prediction history (filterable by emotion & model) |
| `GET` | `/api/predictions/:id` | Retrieve single prediction detail |
| `DELETE` | `/api/predictions/:id` | Delete a prediction record |
| `GET` | `/api/dashboard-stats` | Aggregated KPIs, distributions, and trends |
| `GET` | `/api/model-metrics` | CNN, LSTM, CNN-LSTM evaluation metrics & epoch training curves |
| `POST` | `/api/train-model` | Trigger speaker-disjoint training & artifact regeneration |
| `GET` | `/api/dataset-stats` | Dataset file counts, speaker isolation, imbalance & validation report |
| `POST` | `/api/dataset/upload` | Upload labeled WAV files to dataset storage |
