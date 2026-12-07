import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { CheckCircle2, Cpu, FolderUp, Loader2, RefreshCw } from 'lucide-react';
import {
  fetchDatasetStats,
  triggerModelTraining,
  uploadDatasetFiles,
} from '../services/api';
import {
  DatasetStats,
  EMOTION_META,
  EMOTIONS,
  MODEL_NAMES,
  ModelName,
} from '../shared/types';

export const DatasetManagementPage: React.FC = () => {
  const [stats, setStats] = useState<DatasetStats | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // Upload state
  const [uploadEmotionTag, setUploadEmotionTag] = useState<string>('');
  const [uploading, setUploading] = useState(false);
  const [uploadFeedback, setUploadFeedback] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  // Training state
  const [trainTarget, setTrainTarget] = useState<ModelName | 'ALL'>('ALL');
  const [trainEpochs, setTrainEpochs] = useState<number>(24);
  const [training, setTraining] = useState(false);
  const [trainFeedback, setTrainFeedback] = useState<string | null>(null);

  const loadStats = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await fetchDatasetStats();
      setStats(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to scan datasets.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadStats();
  }, [loadStats]);

  const handleUploadFiles = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const fileList = e.target.files;
    if (!fileList || fileList.length === 0) return;

    setUploading(true);
    setError(null);
    setUploadFeedback(null);
    try {
      const files = Array.from(fileList);
      const res = await uploadDatasetFiles(files, uploadEmotionTag || undefined);
      setStats(res.stats);
      const rejMsg = res.rejected.length
        ? ` (${res.rejected.length} rejected — invalid WAV format)`
        : '';
      setUploadFeedback(`Uploaded ${res.uploaded_count} valid WAV file(s) to ml/datasets/${rejMsg}.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Dataset upload failed.');
    } finally {
      setUploading(false);
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  };

  const handleTrainModels = async () => {
    setTraining(true);
    setError(null);
    setTrainFeedback(null);
    try {
      const res = await triggerModelTraining(trainTarget, trainEpochs);
      setTrainFeedback(
        `Trained ${res.trained_models.join(', ')} for ${res.epochs} epochs in ${(
          res.elapsed_ms / 1000
        ).toFixed(2)}s. Best model: ${res.best_model}. Artifacts and SQLite metrics updated.`
      );
      await loadStats();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Training run failed.');
    } finally {
      setTraining(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-display font-bold text-white">
            Dataset Management &amp; Training
          </h1>
          <p className="text-sm text-slate-400 mt-0.5">
            Ingest RAVDESS, TESS, EMO-DB, or custom labeled WAV corpora with speaker-disjoint splits
            and real model retraining.
          </p>
        </div>

        <button
          type="button"
          onClick={loadStats}
          className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-medium text-slate-300 bg-[#0E1525] border border-slate-700/80 rounded-lg hover:text-white hover:border-slate-500 transition-colors cursor-pointer whitespace-nowrap"
        >
          <RefreshCw className="w-3.5 h-3.5" aria-hidden="true" />
          <span>Rescan Datasets</span>
        </button>
      </div>

      {error && (
        <div role="alert" className="rounded-xl p-4 bg-red-500/10 border border-red-500/30 text-sm text-red-300">
          {error}
        </div>
      )}

      {stats && (
        <>
          {/* KPI Strip */}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-5">
            <div className="glass-panel rounded-xl p-5 space-y-1">
              <p className="text-xs text-slate-400">Validated WAV Files</p>
              <p className="text-3xl font-mono tabular-nums font-bold text-white" data-testid="dataset-valid-count">
                {stats.validFiles}
              </p>
              <p className="text-xs text-slate-400 font-mono tabular-nums">
                {stats.invalidFiles} invalid · {stats.totalDurationSec.toFixed(0)}s total audio
              </p>
            </div>

            <div className="glass-panel rounded-xl p-5 space-y-1">
              <p className="text-xs text-slate-400">Unique Speakers</p>
              <p className="text-3xl font-mono tabular-nums font-bold text-cyan-300">
                {stats.uniqueSpeakers}
              </p>
              <p className="text-xs text-slate-400">
                {stats.speakerIsolatedSplit
                  ? 'Speaker-disjoint split active'
                  : 'Stratified split (< 4 speakers)'}
              </p>
            </div>

            <div className="glass-panel rounded-xl p-5 space-y-1">
              <p className="text-xs text-slate-400">Train / Val / Test Split</p>
              <p className="text-2xl font-mono tabular-nums font-bold text-indigo-300 pt-1">
                {stats.splits.train} / {stats.splits.validation} / {stats.splits.test}
              </p>
              <p className="text-xs text-slate-400">Prevents speaker leakage across folds</p>
            </div>

            <div className="glass-panel rounded-xl p-5 space-y-1">
              <p className="text-xs text-slate-400">Class Imbalance Ratio</p>
              <p className="text-3xl font-mono tabular-nums font-bold text-slate-100">
                {stats.imbalanceRatio.toFixed(2)}x
              </p>
              <p className="text-xs text-slate-400">Balanced inverse class weights applied</p>
            </div>
          </div>

          {/* Dataset Upload + Real Training Controls */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="glass-panel rounded-xl p-6 space-y-4">
              <div>
                <h2 className="text-base font-display font-semibold text-white">
                  Upload Labeled Dataset WAV Files
                </h2>
                <p className="text-xs text-slate-400 mt-0.5">
                  Auto-parses RAVDESS (<span className="font-mono">03-01-05-...-12.wav</span>),
                  TESS (<span className="font-mono">OAF_back_happy.wav</span>), and EMO-DB (
                  <span className="font-mono">03a01Fa.wav</span>). Or choose a folder label for
                  custom WAVs.
                </p>
              </div>

              <div className="flex flex-wrap items-center gap-3">
                <label className="flex items-center gap-2 text-xs text-slate-300">
                  <span>Optional label tag</span>
                  <select
                    value={uploadEmotionTag}
                    onChange={(e) => setUploadEmotionTag(e.target.value)}
                    className="bg-[#090F1D] border border-slate-700 rounded-lg px-3 py-2 text-xs text-slate-200 focus:outline-none focus:border-indigo-500"
                  >
                    <option value="">Auto-detect from filename</option>
                    {EMOTIONS.map((e) => (
                      <option key={e} value={e.toLowerCase()}>
                        {e}
                      </option>
                    ))}
                  </select>
                </label>

                <input
                  ref={fileInputRef}
                  id="dataset-upload-input"
                  type="file"
                  accept=".wav,audio/wav"
                  multiple
                  onChange={handleUploadFiles}
                  className="sr-only"
                />
                <label
                  htmlFor="dataset-upload-input"
                  className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold text-white rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-600/80 cursor-pointer transition-colors"
                >
                  {uploading ? (
                    <Loader2 className="w-3.5 h-3.5 animate-spin" aria-hidden="true" />
                  ) : (
                    <FolderUp className="w-3.5 h-3.5 text-indigo-300" aria-hidden="true" />
                  )}
                  <span>{uploading ? 'Validating & Uploading...' : 'Upload WAV Files'}</span>
                </label>
              </div>

              {uploadFeedback && (
                <div className="rounded-lg p-3 bg-emerald-500/10 border border-emerald-500/30 text-xs text-emerald-300 flex items-center gap-2">
                  <CheckCircle2 className="w-4 h-4 shrink-0" aria-hidden="true" />
                  <span>{uploadFeedback}</span>
                </div>
              )}

              {/* Detected Corpus Formats */}
              <div className="pt-3 border-t border-slate-800/80">
                <p className="text-xs text-slate-400 mb-2">Detected Dataset Sources in ml/datasets/</p>
                <div className="flex flex-wrap gap-x-5 gap-y-1.5 text-xs font-mono text-slate-200">
                  {Object.entries(stats.formats).map(([fmt, count]) => (
                    <span key={fmt}>
                      {fmt}: <strong className="text-indigo-300">{count}</strong>
                    </span>
                  ))}
                </div>
              </div>
            </div>

            <div className="glass-panel rounded-xl p-6 space-y-4">
              <div>
                <h2 className="text-base font-display font-semibold text-white">
                  Train &amp; Re-Evaluate Deep Learning Models
                </h2>
                <p className="text-xs text-slate-400 mt-0.5">
                  Runs real DSP feature extraction, train-only scaler fitting, Adam optimization,
                  and speaker-disjoint test evaluation. Saves artifacts to{' '}
                  <span className="font-mono text-slate-300">ml/saved_models/</span>.
                </p>
              </div>

              <div className="flex flex-wrap items-center gap-4">
                <label className="flex items-center gap-2 text-xs text-slate-300">
                  <span>Architecture</span>
                  <select
                    value={trainTarget}
                    onChange={(e) => setTrainTarget(e.target.value as ModelName | 'ALL')}
                    className="bg-[#090F1D] border border-slate-700 rounded-lg px-3 py-2 text-xs font-mono text-slate-200 focus:outline-none focus:border-indigo-500"
                  >
                    <option value="ALL">All Models (CNN, LSTM, CNN-LSTM)</option>
                    {MODEL_NAMES.map((m) => (
                      <option key={m} value={m}>
                        {m} only
                      </option>
                    ))}
                  </select>
                </label>

                <label className="flex items-center gap-2 text-xs text-slate-300">
                  <span>Epochs</span>
                  <input
                    type="number"
                    min={8}
                    max={40}
                    value={trainEpochs}
                    onChange={(e) => setTrainEpochs(Math.max(8, Math.min(40, Number(e.target.value) || 20)))}
                    className="w-20 bg-[#090F1D] border border-slate-700 rounded-lg px-3 py-2 text-xs font-mono tabular-nums text-slate-200 focus:outline-none focus:border-indigo-500"
                  />
                </label>
              </div>

              <button
                type="button"
                disabled={training}
                onClick={handleTrainModels}
                className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg text-sm font-semibold text-white bg-gradient-to-r from-indigo-600 to-blue-600 hover:from-indigo-500 hover:to-blue-500 disabled:opacity-50 transition-all cursor-pointer whitespace-nowrap"
              >
                {training ? (
                  <Loader2 className="w-4 h-4 animate-spin" aria-hidden="true" />
                ) : (
                  <Cpu className="w-4 h-4" aria-hidden="true" />
                )}
                <span>{training ? 'Training Neural Networks...' : 'Start Model Training'}</span>
              </button>

              {trainFeedback && (
                <div
                  data-testid="training-success-banner"
                  className="rounded-lg p-3 bg-emerald-500/10 border border-emerald-500/30 text-xs text-emerald-300 flex items-start gap-2 leading-relaxed"
                >
                  <CheckCircle2 className="w-4 h-4 shrink-0 mt-0.5" aria-hidden="true" />
                  <span>{trainFeedback}</span>
                </div>
              )}
            </div>
          </div>

          {/* Emotion Class Distribution & Inverse Weights */}
          <div className="glass-panel rounded-xl p-6 space-y-4">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
              <div>
                <h2 className="text-base font-display font-semibold text-white">
                  Emotion Class Distribution &amp; Loss Weighting
                </h2>
                <p className="text-xs text-slate-400 mt-0.5">
                  Validated sample count per class across all integrated datasets
                </p>
              </div>
              {loading && <span className="text-xs text-slate-400">Scanning...</span>}
            </div>

            <div className="h-[250px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={stats.emotionDistribution}
                  margin={{ top: 8, right: 16, left: -16, bottom: 0 }}
                >
                  <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="rgba(148,163,184,0.1)" />
                  <XAxis dataKey="emotion" tick={{ fill: '#CBD5E1', fontSize: 12 }} axisLine={{ stroke: '#1E293B' }} tickLine={false} />
                  <YAxis allowDecimals={false} tick={{ fill: '#94A3B8', fontSize: 11, fontFamily: 'JetBrains Mono' }} axisLine={{ stroke: '#1E293B' }} tickLine={false} />
                  <Tooltip
                    contentStyle={{ backgroundColor: '#0E1525', borderColor: 'rgba(148,163,184,0.2)', borderRadius: '8px', fontSize: '12px', color: '#F1F5F9' }}
                    formatter={(val: unknown, _name: unknown, props: { payload?: { classWeight?: number } }) => [
                      `${val} files (weight: ${props.payload?.classWeight ?? 1}x)`,
                      'Samples',
                    ]}
                  />
                  <Bar dataKey="count" radius={[6, 6, 0, 0]} maxBarSize={42}>
                    {stats.emotionDistribution.map((entry) => (
                      <Cell key={entry.emotion} fill={EMOTION_META[entry.emotion].color} fillOpacity={0.88} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Audio Validation Diagnostics */}
          {stats.invalidDetails.length > 0 && (
            <div className="glass-panel rounded-xl p-6 space-y-3">
              <h2 className="text-base font-display font-semibold text-amber-300">
                Dataset Validation Warnings ({stats.invalidFiles})
              </h2>
              <ul className="space-y-2 text-xs text-slate-300 font-mono">
                {stats.invalidDetails.map((d) => (
                  <li key={d.filename} className="border-b border-slate-800/60 pb-2">
                    <span className="text-slate-100">{d.filename}</span> —{' '}
                    <span className="text-amber-300/90">{d.error}</span>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </>
      )}
    </div>
  );
};
