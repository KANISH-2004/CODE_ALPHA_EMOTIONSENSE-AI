import React, { useEffect, useRef, useState } from 'react';
import { FileAudio, Loader2, Play, Sparkles, UploadCloud, X } from 'lucide-react';
import { PredictionResultPanel } from '../components/PredictionResultPanel';
import {
  fetchDatasetStats,
  getDatasetSampleAudioUrl,
  predictDatasetSample,
  predictUploadedAudio,
} from '../services/api';
import {
  DatasetFileSummary,
  EMOTION_META,
  MODEL_NAMES,
  ModelName,
  PredictionResult,
} from '../shared/types';
import { ensureWavBlob } from '../utils/audioWav';

export const AudioUploadPage: React.FC = () => {
  const [selectedModel, setSelectedModel] = useState<ModelName>('CNN-LSTM');
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [selectedSample, setSelectedSample] = useState<DatasetFileSummary | null>(null);
  const [samples, setSamples] = useState<DatasetFileSummary[]>([]);
  const [dragOver, setDragOver] = useState(false);
  const [processing, setProcessing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<PredictionResult | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    fetchDatasetStats()
      .then((stats) => setSamples(stats.sampleFiles.slice(0, 16)))
      .catch(() => {});
  }, []);

  useEffect(() => {
    return () => {
      if (previewUrl && previewUrl.startsWith('blob:')) {
        URL.revokeObjectURL(previewUrl);
      }
    };
  }, [previewUrl]);

  const handleSelectFile = (chosen: File | undefined) => {
    if (!chosen) return;
    setError(null);
    setResult(null);
    setSelectedSample(null);
    if (previewUrl && previewUrl.startsWith('blob:')) URL.revokeObjectURL(previewUrl);
    setFile(chosen);
    setPreviewUrl(URL.createObjectURL(chosen));
  };

  const handleSelectSample = (sample: DatasetFileSummary) => {
    setError(null);
    setResult(null);
    if (previewUrl && previewUrl.startsWith('blob:')) URL.revokeObjectURL(previewUrl);
    setFile(null);
    setSelectedSample(sample);
    setPreviewUrl(getDatasetSampleAudioUrl(sample.relativePath));
  };

  const handleClearSelection = () => {
    if (previewUrl && previewUrl.startsWith('blob:')) URL.revokeObjectURL(previewUrl);
    setFile(null);
    setSelectedSample(null);
    setPreviewUrl(null);
    setError(null);
    setResult(null);
    if (fileInputRef.current) fileInputRef.current.value = '';
  };

  const handleAnalyze = async () => {
    if (!file && !selectedSample) {
      setError('Please upload a WAV/audio file or select a sample recording below.');
      return;
    }

    setProcessing(true);
    setError(null);

    try {
      let prediction: PredictionResult;
      if (selectedSample) {
        prediction = await predictDatasetSample(selectedSample.relativePath, selectedModel);
      } else if (file) {
        let payloadBlob: Blob = file;
        let payloadName = file.name;
        if (!file.name.toLowerCase().endsWith('.wav')) {
          try {
            payloadBlob = await ensureWavBlob(file);
            payloadName = `${file.name.replace(/\.[^.]+$/, '')}.wav`;
          } catch {
            // Let the backend validator report invalid/corrupt audio cleanly
          }
        }
        prediction = await predictUploadedAudio(payloadBlob, payloadName, selectedModel);
      } else {
        return;
      }
      setResult(prediction);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Audio analysis failed.');
    } finally {
      setProcessing(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-display font-bold text-white">Audio Upload &amp; Analysis</h1>
          <p className="text-sm text-slate-400 mt-0.5">
            Upload a speech recording (.wav primary format) or audition a dataset recording to
            extract acoustic features and run trained model inference.
          </p>
        </div>

        <div
          className="inline-flex items-center gap-1 p-1 rounded-lg bg-[#0E1525] border border-slate-800"
          role="group"
          aria-label="Choose prediction model"
        >
          {MODEL_NAMES.map((m) => (
            <button
              key={m}
              type="button"
              onClick={() => setSelectedModel(m)}
              className={`px-3 py-1.5 text-xs font-mono font-medium rounded-md transition-colors cursor-pointer whitespace-nowrap ${
                selectedModel === m
                  ? 'bg-indigo-600 text-white'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              {m}
            </button>
          ))}
        </div>
      </div>

      {/* Upload Dropzone + Active Audio Playback */}
      <div className="glass-panel rounded-xl p-6 space-y-5">
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragOver(true);
          }}
          onDragLeave={() => setDragOver(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragOver(false);
            handleSelectFile(e.dataTransfer.files?.[0]);
          }}
          className={`rounded-xl border-2 border-dashed p-8 text-center transition-colors ${
            dragOver
              ? 'border-indigo-400 bg-indigo-500/10'
              : 'border-slate-700/80 bg-[#090F1D]/60 hover:border-slate-600'
          }`}
        >
          <input
            ref={fileInputRef}
            id="audio-upload-input"
            type="file"
            accept=".wav,audio/wav,audio/*"
            onChange={(e) => handleSelectFile(e.target.files?.[0])}
            className="sr-only"
          />
          <UploadCloud className="w-9 h-9 text-indigo-400 mx-auto mb-3" aria-hidden="true" />
          <p className="text-sm font-medium text-slate-200">
            Drag and drop a WAV speech recording here, or browse from disk
          </p>
          <p className="text-xs text-slate-400 mt-1">
            Primary format: 16-bit/24-bit/32-bit PCM WAV (0.25s – 30s, max 15 MB)
          </p>
          <div className="mt-4">
            <label
              htmlFor="audio-upload-input"
              className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold text-white rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-600/80 cursor-pointer transition-colors"
            >
              <FileAudio className="w-4 h-4 text-indigo-300" aria-hidden="true" />
              <span>Choose Audio File</span>
            </label>
          </div>
        </div>

        {(file || selectedSample) && (
          <div className="rounded-xl p-4 bg-[#090F1D] border border-slate-800 space-y-4">
            <div className="flex items-center justify-between gap-4">
              <div className="min-w-0">
                <p className="text-sm font-mono font-medium text-white truncate">
                  {file ? file.name : selectedSample?.filename}
                </p>
                <p className="text-xs text-slate-400 mt-0.5">
                  {file
                    ? `${(file.size / 1024).toFixed(1)} KB · Uploaded file`
                    : `${selectedSample?.format} · ${selectedSample?.speakerId} · ${selectedSample?.duration}s · ${selectedSample?.sampleRate} Hz`}
                </p>
              </div>
              <button
                type="button"
                onClick={handleClearSelection}
                aria-label="Remove selected audio"
                className="p-1.5 text-slate-400 hover:text-white rounded-lg hover:bg-slate-800 cursor-pointer"
              >
                <X className="w-4 h-4" aria-hidden="true" />
              </button>
            </div>

            {previewUrl && <audio controls src={previewUrl} className="w-full h-10" />}

            <div className="flex flex-wrap items-center gap-3">
              <button
                type="button"
                disabled={processing}
                onClick={handleAnalyze}
                className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg text-sm font-semibold text-white bg-gradient-to-r from-indigo-600 to-blue-600 hover:from-indigo-500 hover:to-blue-500 disabled:opacity-50 transition-all cursor-pointer whitespace-nowrap"
              >
                {processing ? (
                  <Loader2 className="w-4 h-4 animate-spin" aria-hidden="true" />
                ) : (
                  <Sparkles className="w-4 h-4" aria-hidden="true" />
                )}
                <span>
                  {processing
                    ? `Running DSP & ${selectedModel} Inference...`
                    : `Predict Emotion (${selectedModel})`}
                </span>
              </button>
            </div>
          </div>
        )}

        {error && (
          <div
            role="alert"
            className="rounded-lg p-3.5 bg-red-500/10 border border-red-500/30 text-sm text-red-300"
          >
            {error}
          </div>
        )}
      </div>

      {/* Quick Audition Real Dataset WAV Samples */}
      {samples.length > 0 && (
        <div className="glass-panel rounded-xl p-6 space-y-4">
          <div className="flex items-baseline justify-between gap-4 flex-wrap">
            <div>
              <h2 className="text-base font-display font-semibold text-white">
                Audition Dataset WAV Recordings
              </h2>
              <p className="text-xs text-slate-400 mt-0.5">
                Load any real on-disk WAV sample from{' '}
                <span className="font-mono text-slate-300">ml/datasets/</span> to play back and test
                end-to-end inference
              </p>
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
            {samples.slice(0, 8).map((s) => {
              const meta = EMOTION_META[s.emotion];
              const active = selectedSample?.relativePath === s.relativePath;
              return (
                <button
                  key={s.relativePath}
                  type="button"
                  onClick={() => handleSelectSample(s)}
                  className={`text-left p-3.5 rounded-lg border transition-all cursor-pointer ${
                    active
                      ? 'bg-indigo-500/15 border-indigo-400'
                      : 'bg-[#090F1D] border-slate-800 hover:border-slate-600'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-semibold" style={{ color: meta.color }}>
                      {s.emotion}
                    </span>
                    <Play className="w-3.5 h-3.5 text-slate-400" aria-hidden="true" />
                  </div>
                  <p className="text-xs font-mono text-slate-200 truncate mt-1.5">{s.filename}</p>
                  <p className="text-[11px] text-slate-500 font-mono tabular-nums mt-0.5">
                    {s.speakerId} · {s.duration}s
                  </p>
                </button>
              );
            })}
          </div>
        </div>
      )}

      {result && <PredictionResultPanel result={result} />}
    </div>
  );
};
