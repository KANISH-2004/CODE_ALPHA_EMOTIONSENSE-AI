import React, { useCallback, useEffect, useState } from 'react';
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
import { ArrowRight, Mic, RefreshCw, Trash2, Upload } from 'lucide-react';
import { deletePrediction, fetchDashboardStats } from '../services/api';
import { DashboardStats, EMOTION_META } from '../shared/types';
import type { AppPage } from './LandingPage';

export const DashboardPage: React.FC<{
  onNavigate: (page: AppPage) => void;
}> = ({ onNavigate }) => {
  const [stats, setStats] = useState<DashboardStats | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [deletingId, setDeletingId] = useState<number | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await fetchDashboardStats();
      setStats(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load dashboard metrics.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  const handleDelete = async (id: number) => {
    setDeletingId(id);
    try {
      await deletePrediction(id);
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not delete prediction.');
    } finally {
      setDeletingId(null);
    }
  };

  if (loading && !stats) {
    return (
      <div className="space-y-6">
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-5">
          {[1, 2, 3, 4].map((i) => (
            <div key={i} className="glass-panel rounded-xl p-5 h-28 animate-pulse" />
          ))}
        </div>
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          <div className="lg:col-span-7 glass-panel rounded-xl h-72 animate-pulse" />
          <div className="lg:col-span-5 glass-panel rounded-xl h-72 animate-pulse" />
        </div>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-display font-bold text-white">Overview Dashboard</h1>
          <p className="text-sm text-slate-400 mt-0.5">
            Live prediction activity, trained model validation accuracy, and vocal emotion distribution.
          </p>
        </div>
        <div className="flex items-center gap-3">
          <button
            type="button"
            onClick={load}
            className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-medium text-slate-300 bg-[#0E1525] border border-slate-700/80 rounded-lg hover:text-white hover:border-slate-500 transition-colors cursor-pointer whitespace-nowrap"
          >
            <RefreshCw className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Refresh</span>
          </button>
          <button
            type="button"
            onClick={() => onNavigate('live')}
            className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold text-white rounded-lg bg-gradient-to-r from-indigo-600 to-blue-600 hover:from-indigo-500 hover:to-blue-500 transition-all cursor-pointer whitespace-nowrap"
          >
            <Mic className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Live Recording</span>
          </button>
        </div>
      </div>

      {error && (
        <div
          role="alert"
          className="rounded-xl p-4 bg-red-500/10 border border-red-500/30 text-sm text-red-300"
        >
          {error}
        </div>
      )}

      {stats && (
        <>
          {/* 4 KPI Summary Cards */}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-5">
            <div className="glass-panel rounded-xl p-5 space-y-1.5">
              <p className="text-xs text-slate-400">Audio Samples Analyzed</p>
              <p
                className="text-3xl font-mono tabular-nums font-bold text-white"
                data-testid="kpi-total-predictions"
              >
                {stats.totalPredictions}
              </p>
              <p className="text-xs text-slate-400 font-mono tabular-nums">
                {stats.totalAudioRecords} stored file{' '}
                {stats.totalAudioRecords === 1 ? 'record' : 'records'}
              </p>
            </div>

            <div className="glass-panel rounded-xl p-5 space-y-1.5">
              <p className="text-xs text-slate-400">Best Model Test Accuracy</p>
              <p
                className="text-3xl font-mono tabular-nums font-bold text-indigo-300"
                data-testid="kpi-best-accuracy"
              >
                {(stats.bestModelAccuracy * 100).toFixed(1)}%
              </p>
              <p className="text-xs text-slate-400">
                Selected architecture: <span className="text-slate-200 font-mono">{stats.bestModel}</span>
              </p>
            </div>

            <div className="glass-panel rounded-xl p-5 space-y-1.5">
              <p className="text-xs text-slate-400">Mean Softmax Confidence</p>
              <p className="text-3xl font-mono tabular-nums font-bold text-cyan-300">
                {stats.totalPredictions > 0 ? `${(stats.avgConfidence * 100).toFixed(1)}%` : '—'}
              </p>
              <p className="text-xs text-slate-400">Uncalibrated top-class score</p>
            </div>

            <div className="glass-panel rounded-xl p-5 space-y-1.5">
              <p className="text-xs text-slate-400">Mean Inference Latency</p>
              <p className="text-3xl font-mono tabular-nums font-bold text-slate-100">
                {stats.totalPredictions > 0 ? `${stats.avgProcessingTimeMs.toFixed(1)} ms` : '—'}
              </p>
              <p className="text-xs text-slate-400">DSP + neural forward pass</p>
            </div>
          </div>

          {/* Charts Row */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            <div className="lg:col-span-7 glass-panel rounded-xl p-6 space-y-4">
              <div className="flex items-baseline justify-between gap-4">
                <div>
                  <h2 className="text-base font-display font-semibold text-white">
                    Predicted Emotion Distribution
                  </h2>
                  <p className="text-xs text-slate-400 mt-0.5">
                    Count of recorded predictions logged in SQLite across all 8 emotion classes
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => onNavigate('analytics')}
                  className="text-xs font-medium text-indigo-400 hover:text-indigo-300 whitespace-nowrap cursor-pointer"
                >
                  Full analytics &rarr;
                </button>
              </div>

              <div className="h-[250px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={stats.emotionDistribution}
                    margin={{ top: 8, right: 12, left: -18, bottom: 0 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="rgba(148,163,184,0.1)" />
                    <XAxis
                      dataKey="emotion"
                      tick={{ fill: '#CBD5E1', fontSize: 11 }}
                      axisLine={{ stroke: '#1E293B' }}
                      tickLine={false}
                    />
                    <YAxis
                      allowDecimals={false}
                      tick={{ fill: '#94A3B8', fontSize: 11, fontFamily: 'JetBrains Mono' }}
                      axisLine={{ stroke: '#1E293B' }}
                      tickLine={false}
                    />
                    <Tooltip
                      cursor={{ fill: 'rgba(148,163,184,0.06)' }}
                      contentStyle={{
                        backgroundColor: '#0E1525',
                        borderColor: 'rgba(148,163,184,0.2)',
                        borderRadius: '8px',
                        fontSize: '12px',
                        color: '#F1F5F9',
                      }}
                    />
                    <Bar dataKey="count" name="Predictions" radius={[6, 6, 0, 0]} maxBarSize={36}>
                      {stats.emotionDistribution.map((entry) => (
                        <Cell
                          key={entry.emotion}
                          fill={EMOTION_META[entry.emotion].color}
                          fillOpacity={0.88}
                        />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="lg:col-span-5 glass-panel rounded-xl p-6 flex flex-col justify-between gap-4">
              <div>
                <h2 className="text-base font-display font-semibold text-white">
                  Inference Usage by Architecture
                </h2>
                <p className="text-xs text-slate-400 mt-0.5">
                  Predictions executed per trained model artifact
                </p>
              </div>

              <div className="space-y-4">
                {stats.modelUsage.map((m) => {
                  const pct =
                    stats.totalPredictions > 0
                      ? Math.round((m.count / stats.totalPredictions) * 100)
                      : 0;
                  return (
                    <div key={m.model_name} className="space-y-1.5">
                      <div className="flex items-center justify-between text-xs">
                        <span className="font-mono font-medium text-slate-200">{m.model_name}</span>
                        <span className="font-mono tabular-nums text-slate-400">
                          {m.count} runs · avg conf{' '}
                          {m.count > 0 ? `${(m.avg_confidence * 100).toFixed(1)}%` : '—'}
                        </span>
                      </div>
                      <div className="h-2 rounded-full bg-slate-800/90 overflow-hidden">
                        <div
                          className="h-full rounded-full bg-gradient-to-r from-indigo-500 to-blue-500 transition-all"
                          style={{ width: `${pct}%` }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>

              <div className="pt-4 border-t border-slate-800/80 flex items-center justify-between gap-3">
                <button
                  type="button"
                  onClick={() => onNavigate('models')}
                  className="text-xs font-medium text-indigo-400 hover:text-indigo-300 cursor-pointer"
                >
                  Inspect model evaluation &rarr;
                </button>
                <button
                  type="button"
                  onClick={() => onNavigate('upload')}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-200 bg-slate-800/80 hover:bg-slate-700/80 rounded-lg transition-colors cursor-pointer"
                >
                  <Upload className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>Upload Audio</span>
                </button>
              </div>
            </div>
          </div>

          {/* Recent Predictions Table */}
          <div className="glass-panel rounded-xl overflow-hidden">
            <div className="px-6 py-4 border-b border-slate-800/80 flex items-center justify-between gap-4">
              <div>
                <h2 className="text-base font-display font-semibold text-white">
                  Recent Predictions
                </h2>
                <p className="text-xs text-slate-400 mt-0.5">
                  Persisted SQLite inference log · delete any individual entry at any time
                </p>
              </div>
              {stats.recentPredictions.length > 0 && (
                <button
                  type="button"
                  onClick={() => onNavigate('analytics')}
                  className="text-xs font-medium text-indigo-400 hover:text-indigo-300 whitespace-nowrap cursor-pointer"
                >
                  View all history
                </button>
              )}
            </div>

            {stats.recentPredictions.length === 0 ? (
              <div className="p-10 text-center space-y-4">
                <p className="text-sm text-slate-300">
                  No voice recordings have been analyzed yet. Upload a WAV file, audition a dataset
                  sample, or record through your microphone to log your first real prediction.
                </p>
                <div className="flex flex-wrap items-center justify-center gap-3">
                  <button
                    type="button"
                    onClick={() => onNavigate('upload')}
                    className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold text-white rounded-lg bg-gradient-to-r from-indigo-600 to-blue-600 hover:from-indigo-500 hover:to-blue-500 cursor-pointer"
                  >
                    <span>Analyze First Recording</span>
                    <ArrowRight className="w-3.5 h-3.5" aria-hidden="true" />
                  </button>
                  <button
                    type="button"
                    onClick={() => onNavigate('live')}
                    className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium text-slate-200 bg-[#0E1525] border border-slate-700/80 rounded-lg hover:border-slate-500 cursor-pointer"
                  >
                    <Mic className="w-3.5 h-3.5 text-indigo-400" aria-hidden="true" />
                    <span>Open Live Detection</span>
                  </button>
                </div>
              </div>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse text-sm">
                  <thead>
                    <tr className="border-b border-slate-800/80 text-xs text-slate-400">
                      <th className="py-3 px-6 font-medium">Recording</th>
                      <th className="py-3 px-4 font-medium">Predicted Emotion</th>
                      <th className="py-3 px-4 font-medium text-right">Confidence</th>
                      <th className="py-3 px-4 font-medium">Model</th>
                      <th className="py-3 px-4 font-medium text-right">Duration</th>
                      <th className="py-3 px-4 font-medium text-right">Latency</th>
                      <th className="py-3 px-6 font-medium text-right">Action</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/60">
                    {stats.recentPredictions.map((row) => {
                      const meta = EMOTION_META[row.predicted_emotion];
                      return (
                        <tr
                          key={row.id}
                          className="hover:bg-slate-800/30 transition-colors"
                        >
                          <td className="py-3 px-6">
                            <div className="font-mono text-xs text-slate-200 truncate max-w-[200px]">
                              {row.filename}
                            </div>
                            <div className="text-[11px] text-slate-500">
                              {row.source_type} · {new Date(row.created_at).toLocaleTimeString()}
                            </div>
                          </td>
                          <td className="py-3 px-4 font-semibold" style={{ color: meta.color }}>
                            {row.predicted_emotion}
                          </td>
                          <td className="py-3 px-4 text-right font-mono tabular-nums text-slate-200">
                            {(row.confidence * 100).toFixed(1)}%
                          </td>
                          <td className="py-3 px-4 font-mono text-xs text-slate-300">
                            {row.model_name}
                          </td>
                          <td className="py-3 px-4 text-right font-mono tabular-nums text-slate-300">
                            {row.duration.toFixed(2)}s
                          </td>
                          <td className="py-3 px-4 text-right font-mono tabular-nums text-slate-400">
                            {row.processing_time.toFixed(1)} ms
                          </td>
                          <td className="py-3 px-6 text-right">
                            <button
                              type="button"
                              disabled={deletingId === row.id}
                              onClick={() => handleDelete(row.id)}
                              aria-label={`Delete prediction ${row.id} (${row.filename})`}
                              className="inline-flex items-center justify-center p-1.5 text-slate-400 hover:text-red-400 rounded-md hover:bg-red-500/10 transition-colors cursor-pointer disabled:opacity-40"
                            >
                              <Trash2 className="w-4 h-4" aria-hidden="true" />
                            </button>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </>
      )}
    </div>
  );
};
