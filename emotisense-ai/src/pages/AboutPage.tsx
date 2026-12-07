import React from 'react';
import { ShieldAlert } from 'lucide-react';

export const AboutPage: React.FC = () => {
  return (
    <div className="space-y-6 max-w-5xl">
      <div>
        <h1 className="text-2xl font-display font-bold text-white">About EMOTISENSE AI</h1>
        <p className="text-sm text-slate-400 mt-0.5">
          System objective, acoustic signal processing methodology, neural architectures, and
          reproducible deployment instructions.
        </p>
      </div>

      {/* Scientific Transparency Notice */}
      <div className="rounded-xl p-5 bg-[#0E1525] border border-indigo-500/30 flex items-start gap-3">
        <ShieldAlert className="w-5 h-5 text-indigo-400 shrink-0 mt-0.5" aria-hidden="true" />
        <div className="space-y-1 text-sm text-slate-300 leading-relaxed">
          <h2 className="font-display font-semibold text-white">
            Scientific Scope &amp; Ethical Boundary
          </h2>
          <p>
            EMOTISENSE AI classifies observable acoustic and prosodic patterns in speech audio
            (pitch contour, harmonic structure, spectral centroid, energy dynamics, and cepstral
            coefficients) associated with emotional expression in speech corpora. Softmax output
            scores are uncalibrated class probabilities and do not claim certainty about a
            speaker&apos;s actual internal emotional state.
          </p>
        </div>
      </div>

      {/* Methodology & Pipeline */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <div className="glass-panel rounded-xl p-6 space-y-3">
          <h2 className="text-base font-display font-semibold text-white">
            01. Audio Preprocessing Pipeline
          </h2>
          <ul className="space-y-2 text-sm text-slate-300 leading-relaxed list-disc pl-5">
            <li>RIFF/WAVE decoding (8/16/24/32-bit PCM &amp; Float) with automatic mono mixdown.</li>
            <li>Sample rate normalization to 22,050 Hz and DC offset elimination.</li>
            <li>Duration validation (0.25s – 30s), SNR noise-floor estimation, and silence trimming.</li>
            <li>Peak amplitude normalization (-1 dBFS) and fixed 3.0-second framing for consistent tensor shapes.</li>
          </ul>
        </div>

        <div className="glass-panel rounded-xl p-6 space-y-3">
          <h2 className="text-base font-display font-semibold text-white">
            02. 8-Family Speech Feature Extraction
          </h2>
          <ul className="space-y-2 text-sm text-slate-300 leading-relaxed list-disc pl-5">
            <li>13 MFCCs computed via Radix-2 FFT, 40-band Mel filterbank, and orthonormal DCT-II.</li>
            <li>Log-Mel Spectrogram (40 bands) &amp; 12-bin Pitch Chroma profile.</li>
            <li>Spectral Centroid, 85% Spectral Rolloff, and 6-band Octave Spectral Contrast.</li>
            <li>Frame-wise Zero Crossing Rate (ZCR) and RMS Energy temporal contours.</li>
          </ul>
        </div>
      </div>

      {/* Deep Learning Architectures */}
      <div className="glass-panel rounded-xl p-6 space-y-4">
        <h2 className="text-base font-display font-semibold text-white">
          03. Deep Learning Architectures Compared
        </h2>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-5 text-sm">
          <div className="space-y-1.5">
            <h3 className="font-mono font-semibold text-indigo-300">Model 1: Temporal CNN</h3>
            <p className="text-slate-300 leading-relaxed">
              1D convolution filters scan adjacent acoustic frames to capture local spectral-cepstral
              motifs, followed by global average + max pooling, dropout, and dense softmax classification.
            </p>
          </div>
          <div className="space-y-1.5">
            <h3 className="font-mono font-semibold text-cyan-300">Model 2: Sequential LSTM</h3>
            <p className="text-slate-300 leading-relaxed">
              Gated recurrent LSTM layers (forget, input, cell, and output gates) track long-range
              prosodic cadence and pitch evolution across the utterance timeline.
            </p>
          </div>
          <div className="space-y-1.5">
            <h3 className="font-mono font-semibold text-purple-300">Model 3: Hybrid CNN-LSTM</h3>
            <p className="text-slate-300 leading-relaxed">
              Combines Conv1D + MaxPool1D local pattern extraction with downstream LSTM temporal
              sequence modeling, evaluated on speaker-disjoint folds with class weighting and early stopping.
            </p>
          </div>
        </div>
      </div>

      {/* Technology Stack & Windows CMD Setup */}
      <div className="glass-panel rounded-xl p-6 space-y-4">
        <h2 className="text-base font-display font-semibold text-white">
          04. Technology Stack &amp; Windows CMD Execution
        </h2>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 text-xs">
          <div className="space-y-1">
            <p className="font-semibold text-slate-200">Frontend</p>
            <p className="text-slate-400">React, Vite, Tailwind CSS, Recharts, Lucide, Web Audio &amp; MediaRecorder APIs</p>
          </div>
          <div className="space-y-1">
            <p className="font-semibold text-slate-200">Backend &amp; APIs</p>
            <p className="text-slate-400">Express / Python Flask REST APIs, Multer / Werkzeug validation, SQLite / SQLAlchemy</p>
          </div>
          <div className="space-y-1">
            <p className="font-semibold text-slate-200">Audio &amp; ML</p>
            <p className="text-slate-400">Radix-2 FFT / Librosa, TensorFlow / Keras, CNN, LSTM, CNN-LSTM</p>
          </div>
          <div className="space-y-1">
            <p className="font-semibold text-slate-200">Datasets</p>
            <p className="text-slate-400">RAVDESS, TESS, EMO-DB automatic label &amp; speaker parsers</p>
          </div>
        </div>

        <pre className="rounded-lg bg-[#050810] border border-slate-800 p-4 text-xs font-mono text-slate-300 overflow-x-auto leading-relaxed">
{`:: Windows CMD — Launch Full-Stack Web App
npm install
npm run dev

:: Windows CMD — Local Python TensorFlow / Librosa / Flask Pipeline
python -m venv venv
venv\\Scripts\\activate
pip install -r backend\\requirements.txt
python ml\\train_cnn.py && python ml\\train_lstm.py && python ml\\train_cnn_lstm.py
python backend\\app.py`}
        </pre>
      </div>
    </div>
  );
};
