import React, { useEffect, useMemo, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Award } from 'lucide-react';
import { fetchModelMetrics } from '../services/api';
import {
  EMOTIONS,
  ModelMetricRecord,
  ModelName,
  TrainingEpochRecord,
} from '../shared/types';

export const ModelPerformancePage: React.FC = () => {
  const [metrics, setMetrics] = useState<ModelMetricRecord[]>([]);
  const [history, setHistory] = useState<TrainingEpochRecord[]>([]);
  const [selectedModel, setSelectedModel] = useState<ModelName>('CNN-LSTM');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setLoading(true);
    fetchModelMetrics()
      .then((data) => {
        setMetrics(data.metrics);
        setHistory(data.history);
        const best = data.metrics.find((m) => m.is_best) ?? data.metrics[0];
        if (best) setSelectedModel(best.model_name);
      })
      .catch((err) => setError(err instanceof Error ? err.message : 'Failed to load model metrics.'))
      .finally(() => setLoading(false));
  }, []);

  const activeMetric = useMemo(
    () => metrics.find((m) => m.model_name === selectedModel) ?? metrics[0] ?? null,
    [metrics, selectedModel]
  );

  const activeHistory = useMemo(
    () =>
      history
        .filter((h) => h.model_name === selectedModel)
        .map((h) => ({
          epoch: h.epoch,
          trainAcc: Number((h.training_accuracy * 100).toFixed(1)),
          valAcc: Number((h.validation_accuracy * 100).toFixed(1)),
          trainLoss: h.training_loss,
          valLoss: h.validation_loss,
        })),
    [history, selectedModel]
  );

  const comparisonData = useMemo(
    () =>
      metrics.map((m) => ({
        model: m.model_name,
        Accuracy: Number((m.accuracy * 100).toFixed(1)),
        Precision: Number((m.precision * 100).toFixed(1)),
        Recall: Number((m.recall * 100).toFixed(1)),
        'F1-Score': Number((m.f1_score * 100).toFixed(1)),
      })),
    [metrics]
  );

  const cmMax = useMemo(() => {
    if (!activeMetric) return 1;
    let mx = 1;
    for (const row of activeMetric.confusion_matrix) {
      for (const v of row) if (v > mx) mx = v;
    }
    return mx;
  }, [activeMetric]);

  if (loading) {
    return (
      <div className="space-y-6">
        <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
          {[1, 2, 3].map((i) => (
            <div key={i} className="glass-panel rounded-xl h-36 animate-pulse" />
          ))}
        </div>
        <div className="glass-panel rounded-xl h-72 animate-pulse" />
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-display font-bold text-white">
            Model Performance &amp; Evaluation
          </h1>
          <p className="text-sm text-slate-400 mt-0.5">
            Held-out speaker-disjoint test metrics, training/validation epoch curves, and confusion
            matrices computed from real trained model artifacts.
          </p>
        </div>
      </div>

      {error && (
        <div role="alert" className="rounded-xl p-4 bg-red-500/10 border border-red-500/30 text-sm text-red-300">
          {error}
        </div>
      )}

      {/* 3 Model Summary Cards */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
        {metrics.map((m) => {
          const isSelected = m.model_name === selectedModel;
          return (
            <button
              key={m.model_name}
              type="button"
              onClick={() => setSelectedModel(m.model_name)}
              className={`text-left rounded-xl p-5 transition-all cursor-pointer border ${
                isSelected
                  ? 'bg-indigo-600/15 border-indigo-400'
                  : 'glass-panel hover:border-slate-600'
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <span className="text-base font-display font-bold text-white font-mono">
                  {m.model_name}
                </span>
                {m.is_best && (
                  <span className="inline-flex items-center gap-1 text-xs font-medium text-cyan-300">
                    <Award className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>Best Validation</span>
                  </span>
                )}
              </div>

              <div className="mt-4 grid grid-cols-2 gap-3 text-xs">
                <div>
                  <span className="text-slate-400">Accuracy</span>
                  <p className="text-xl font-mono tabular-nums font-bold text-white mt-0.5">
                    {(m.accuracy * 100).toFixed(1)}%
                  </p>
                </div>
                <div>
                  <span className="text-slate-400">Weighted F1</span>
                  <p className="text-xl font-mono tabular-nums font-bold text-indigo-300 mt-0.5">
                    {(m.f1_score * 100).toFixed(1)}%
                  </p>
                </div>
                <div>
                  <span className="text-slate-400">Precision</span>
                  <p className="font-mono tabular-nums text-slate-200 mt-0.5">
                    {(m.precision * 100).toFixed(1)}%
                  </p>
                </div>
                <div>
                  <span className="text-slate-400">Recall</span>
                  <p className="font-mono tabular-nums text-slate-200 mt-0.5">
                    {(m.recall * 100).toFixed(1)}%
                  </p>
                </div>
              </div>

              <p className="text-[11px] text-slate-500 mt-4 truncate">
                {m.dataset_name} · {new Date(m.trained_at).toLocaleDateString()}
              </p>
            </button>
          );
        })}
      </div>

      {/* Model Comparison Bar Chart */}
      <div className="glass-panel rounded-xl p-6 space-y-4">
        <div>
          <h2 className="text-base font-display font-semibold text-white">
            Architecture Benchmark Comparison (CNN vs LSTM vs CNN-LSTM)
          </h2>
          <p className="text-xs text-slate-400 mt-0.5">
            Test-set Accuracy, Precision, Recall, and Weighted F1-Score (%)
          </p>
        </div>
        <div className="h-[260px] w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={comparisonData} margin={{ top: 8, right: 16, left: -12, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="rgba(148,163,184,0.1)" />
              <XAxis dataKey="model" tick={{ fill: '#E2E8F0', fontSize: 12, fontFamily: 'JetBrains Mono' }} axisLine={{ stroke: '#1E293B' }} tickLine={false} />
              <YAxis domain={[0, 100]} tickFormatter={(v) => `${v}%`} tick={{ fill: '#94A3B8', fontSize: 11, fontFamily: 'JetBrains Mono' }} axisLine={{ stroke: '#1E293B' }} tickLine={false} />
              <Tooltip
                formatter={(v: unknown) => `${Number(v).toFixed(1)}%`}
                contentStyle={{ backgroundColor: '#0E1525', borderColor: 'rgba(148,163,184,0.2)', borderRadius: '8px', fontSize: '12px', color: '#F1F5F9' }}
              />
              <Legend wrapperStyle={{ fontSize: '12px', color: '#CBD5E1' }} />
              <Bar dataKey="Accuracy" fill="#6366F1" radius={[4, 4, 0, 0]} maxBarSize={28} />
              <Bar dataKey="Precision" fill="#38BDF8" radius={[4, 4, 0, 0]} maxBarSize={28} />
              <Bar dataKey="Recall" fill="#A855F7" radius={[4, 4, 0, 0]} maxBarSize={28} />
              <Bar dataKey="F1-Score" fill="#22C55E" radius={[4, 4, 0, 0]} maxBarSize={28} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Epoch Training & Validation Accuracy / Loss Graphs */}
      {activeMetric && (
        <>
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="glass-panel rounded-xl p-6 space-y-4">
              <div>
                <h2 className="text-base font-display font-semibold text-white">
                  {activeMetric.model_name} — Training vs Validation Accuracy
                </h2>
                <p className="text-xs text-slate-400 mt-0.5">
                  Per-epoch accuracy progression with early stopping checkpoint restoration
                </p>
              </div>
              <div className="h-[240px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={activeHistory} margin={{ top: 8, right: 16, left: -12, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.1)" />
                    <XAxis dataKey="epoch" tick={{ fill: '#94A3B8', fontSize: 11, fontFamily: 'JetBrains Mono' }} axisLine={{ stroke: '#1E293B' }} tickLine={false} />
                    <YAxis domain={[0, 100]} tickFormatter={(v) => `${v}%`} tick={{ fill: '#94A3B8', fontSize: 11, fontFamily: 'JetBrains Mono' }} axisLine={{ stroke: '#1E293B' }} tickLine={false} />
                    <Tooltip
                      contentStyle={{ backgroundColor: '#0E1525', borderColor: 'rgba(148,163,184,0.2)', borderRadius: '8px', fontSize: '12px', color: '#F1F5F9' }}
                      formatter={(v: unknown) => `${Number(v).toFixed(1)}%`}
                    />
                    <Legend wrapperStyle={{ fontSize: '12px' }} />
                    <Line type="monotone" dataKey="trainAcc" name="Training Accuracy" stroke="#6366F1" strokeWidth={2} dot={false} />
                    <Line type="monotone" dataKey="valAcc" name="Validation Accuracy" stroke="#06B6D4" strokeWidth={2.2} dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="glass-panel rounded-xl p-6 space-y-4">
              <div>
                <h2 className="text-base font-display font-semibold text-white">
                  {activeMetric.model_name} — Training vs Validation Loss
                </h2>
                <p className="text-xs text-slate-400 mt-0.5">
                  Class-weighted categorical cross-entropy loss across epochs
                </p>
              </div>
              <div className="h-[240px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={activeHistory} margin={{ top: 8, right: 16, left: -12, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.1)" />
                    <XAxis dataKey="epoch" tick={{ fill: '#94A3B8', fontSize: 11, fontFamily: 'JetBrains Mono' }} axisLine={{ stroke: '#1E293B' }} tickLine={false} />
                    <YAxis tick={{ fill: '#94A3B8', fontSize: 11, fontFamily: 'JetBrains Mono' }} axisLine={{ stroke: '#1E293B' }} tickLine={false} />
                    <Tooltip
                      contentStyle={{ backgroundColor: '#0E1525', borderColor: 'rgba(148,163,184,0.2)', borderRadius: '8px', fontSize: '12px', color: '#F1F5F9' }}
                    />
                    <Legend wrapperStyle={{ fontSize: '12px' }} />
                    <Line type="monotone" dataKey="trainLoss" name="Training Loss" stroke="#A855F7" strokeWidth={2} dot={false} />
                    <Line type="monotone" dataKey="valLoss" name="Validation Loss" stroke="#F97316" strokeWidth={2.2} dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          {/* Confusion Matrix & Per-Emotion Classification Report */}
          <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
            <div className="xl:col-span-7 glass-panel rounded-xl p-6 space-y-4 overflow-x-auto">
              <div>
                <h2 className="text-base font-display font-semibold text-white">
                  {activeMetric.model_name} — Confusion Matrix (Test Split)
                </h2>
                <p className="text-xs text-slate-400 mt-0.5">
                  Rows = ground-truth emotion label · Columns = predicted emotion class
                </p>
              </div>

              <table className="w-full border-collapse text-xs font-mono tabular-nums" data-testid="confusion-matrix">
                <thead>
                  <tr>
                    <th className="p-2 text-left text-slate-500 font-normal">True \ Pred</th>
                    {EMOTIONS.map((e) => (
                      <th key={e} className="p-2 text-center text-slate-300 font-medium">
                        {e.slice(0, 3)}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {activeMetric.confusion_matrix.map((row, rIdx) => (
                    <tr key={EMOTIONS[rIdx]}>
                      <td className="p-2 text-slate-300 font-medium whitespace-nowrap">
                        {EMOTIONS[rIdx]}
                      </td>
                      {row.map((val, cIdx) => {
                        const intensity = val / cmMax;
                        const isDiag = rIdx === cIdx;
                        const bg =
                          val === 0
                            ? 'rgba(15, 23, 42, 0.45)'
                            : isDiag
                              ? `rgba(99, 102, 241, ${0.22 + intensity * 0.68})`
                              : `rgba(239, 68, 68, ${0.18 + intensity * 0.55})`;
                        return (
                          <td
                            key={`${rIdx}-${cIdx}`}
                            className="p-2 text-center border border-slate-900/80 rounded-sm"
                            style={{
                              backgroundColor: bg,
                              color: val > 0 ? '#FFFFFF' : '#475569',
                            }}
                          >
                            {val}
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="xl:col-span-5 glass-panel rounded-xl overflow-hidden">
              <div className="px-6 py-4 border-b border-slate-800/80">
                <h2 className="text-base font-display font-semibold text-white">
                  Per-Emotion Classification Report
                </h2>
                <p className="text-xs text-slate-400 mt-0.5">
                  Granular precision, recall, F1-score, and test support for {activeMetric.model_name}
                </p>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse text-xs">
                  <thead>
                    <tr className="border-b border-slate-800/80 text-slate-400">
                      <th className="py-2.5 px-5 font-medium">Emotion</th>
                      <th className="py-2.5 px-3 font-medium text-right">Precision</th>
                      <th className="py-2.5 px-3 font-medium text-right">Recall</th>
                      <th className="py-2.5 px-3 font-medium text-right">F1</th>
                      <th className="py-2.5 px-5 font-medium text-right">Support</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/60 font-mono tabular-nums">
                    {activeMetric.per_class.map((row) => (
                      <tr key={row.emotion} className="hover:bg-slate-800/30">
                        <td className="py-2.5 px-5 font-sans font-medium text-slate-200">
                          {row.emotion}
                        </td>
                        <td className="py-2.5 px-3 text-right text-slate-300">
                          {(row.precision * 100).toFixed(1)}%
                        </td>
                        <td className="py-2.5 px-3 text-right text-slate-300">
                          {(row.recall * 100).toFixed(1)}%
                        </td>
                        <td className="py-2.5 px-3 text-right text-indigo-300 font-semibold">
                          {(row.f1_score * 100).toFixed(1)}%
                        </td>
                        <td className="py-2.5 px-5 text-right text-slate-400">{row.support}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </>
      )}
    </div>
  );
};
